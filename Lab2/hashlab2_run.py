from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from hashbase import RIPEMD320

from hashlab2_algo import (
    RedundancyFunction,
    WindowsOpenCLEngine,
    build_multiple_tables_gpu,
    build_table_gpu,
    find_preimages_multi_gpu,
    find_preimages_single_gpu,
)


def ripemd320_bytes(data: bytes) -> bytes:
    return bytes.fromhex(RIPEMD320().generate_hash(data.hex()))

MESSAGE_BYTES = 32
N_EXPERIMENTS = 10000

STAGE1_K_VALUES: list[int] = [2**20, 2**22, 2**24]
STAGE1_L_VALUES: list[int] = [2**10, 2**11, 2**12]

STAGE2_K_VALUES: list[int] = [2**8, 2**10, 2**12]
STAGE2_L_VALUES: list[int] = [2**5, 2**6, 2**7]

RESULTS_DIR = Path("results")
AUDIT_FILE = RESULTS_DIR / "audit.txt"
STAGE1_CSV = RESULTS_DIR / "stage1_single_table.csv"
STAGE2_CSV = RESULTS_DIR / "stage2_multi_table.csv"
SUMMARY_TXT = RESULTS_DIR / "summary_tables.txt"
STAGE1_DETAILS_FILE = RESULTS_DIR / "stage1_attack_details.txt"


class AuditLogger:
    def __init__(self, path: Path, append: bool = False) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        mode = "a" if append and path.exists() else "w"
        self._file = open(path, mode, encoding="utf-8", buffering=1)
        if mode == "a":
            self._file.write("\n")
            self._file.flush()

    def log(self, message: str, echo: bool = True) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {message}"
        self._file.write(line + "\n")
        self._file.flush()
        if echo:
            print(line, flush=True)

    def close(self) -> None:
        self._file.close()


def create_redundancy_functions(count: int, audit: AuditLogger) -> list[RedundancyFunction]:
    seen: set[bytes] = set()
    r_funcs: list[RedundancyFunction] = []
    while len(r_funcs) < count:
        rf = RedundancyFunction()
        if rf.r not in seen:
            seen.add(rf.r)
            r_funcs.append(rf)

    if count == 1:
        audit.log(f"[create_redundancy_functions] Створено 1 функцію надлишковості: {r_funcs[0]}")
    else:
        audit.log(
            f"[create_redundancy_functions] Створено {count} унікальних функцій надлишковості "
            f"(перша: {r_funcs[0]}, остання: {r_funcs[-1]})"
        )
    return r_funcs


def generate_target_hashes(
    n_experiments: int, audit: AuditLogger
) -> tuple[list[bytes], list[bytes], list[bytes]]:
    t0 = time.perf_counter()
    audit.log(
        f"[generate_target_hashes] Генерація {n_experiments} випадкових "
        f"256-бітових повідомлень та обчислення гешів через RIPEMD320..."
    )
    messages: list[bytes] = []
    full_hashes: list[bytes] = []
    targets: list[bytes] = []

    for _ in range(n_experiments):
        msg = os.urandom(MESSAGE_BYTES)
        full_digest = ripemd320_bytes(msg)
        h = full_digest[-4:]
        messages.append(msg)
        full_hashes.append(full_digest)
        targets.append(h)

    elapsed = time.perf_counter() - t0
    if messages:
        audit.log(
            f"[generate_target_hashes] Згенеровано {n_experiments} гешів за {elapsed:.2f} с. "
            f"Приклад #1: msg(256-bit)=0x{messages[0].hex()}, "
            f"full_ripemd320=0x{full_hashes[0].hex()}, "
            f"truncated_32bit=0x{targets[0].hex()}",
            echo=False,
        )
    return messages, full_hashes, targets


def _pow2_label(val: int) -> str:
    exp = int(round(math.log2(val)))
    if 2**exp == val:
        return f"2^{exp}"
    return str(val)


def append_stage1_attack_detail(
    path: Path,
    K: int,
    L: int,
    R: RedundancyFunction,
    messages: list[bytes],
    full_hashes: list[bytes],
    targets: list[bytes],
    search_results: list[tuple[Optional[bytes], int]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"=== Етап 1: K={_pow2_label(K)} ({K}), L={_pow2_label(L)} ({L}) ===",
        f"Параметри атаки: n=32 біти, K={_pow2_label(K)} ({K}), L={_pow2_label(L)} ({L}), N={len(targets)}",
        f"Функція надлишковості R(x) = r || x, r (96 бітів) = 0x{R.r.hex()}",
    ]

    found_record = False
    for idx, (msg, full_h, trunc_h, (preimage, attempts)) in enumerate(
        zip(messages, full_hashes, targets, search_results), start=1
    ):
        if preimage is not None:
            preimage_full_h = ripemd320_bytes(preimage)
            lines.extend(
                [
                    f"Номер успішного експерименту: {idx} з {len(targets)}",
                    f"Вхідне 256-бітове повідомлення: 0x{msg.hex()}",
                    f"Повне геш-значення RIPEMD-320 (320 бітів): 0x{full_h.hex()}",
                    f"Усічене геш-значення (останні 32 біти): 0x{trunc_h.hex()}",
                    f"Знайдений прообраз R(x) (128 бітів): 0x{preimage.hex()}",
                    f"Геш знайденого прообразу (останні 32 біти): 0x{preimage_full_h[-4:].hex()}",
                    f"Кількість спроб (перевірок різних значень у таблиці передобчислень): {attempts}",
                ]
            )
            found_record = True
            break

    if not found_record:
        lines.append("Прообраз не знайдено в жодному з N експериментів.")

    lines.append("")
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _evaluate_results(
    targets: list[bytes],
    preimages: list[Optional[bytes]],
    elapsed: float,
    audit: AuditLogger,
    stage_label: str,
) -> tuple[int, int]:
    total = len(targets)
    success_count = 0
    fail_count = 0
    logged_success = 0
    logged_fail = 0
    max_examples = 3

    for idx, (target_h, preimage) in enumerate(zip(targets, preimages), start=1):
        if preimage is not None:
            check_h = ripemd320_bytes(preimage)[-4:]
            if check_h != target_h:
                raise AssertionError(
                    f"Помилка перевірки прообразу: h(preimage)=0x{check_h.hex()} != 0x{target_h.hex()}"
                )
            success_count += 1
            if logged_success < max_examples:
                logged_success += 1
                audit.log(
                    f"[{stage_label}] Приклад успіху #{logged_success} (ітерація {idx}): "
                    f"target_h=0x{target_h.hex()} -> preimage=0x{preimage.hex()} (перевірка OK)",
                    echo=False,
                )
        else:
            fail_count += 1
            if logged_fail < max_examples:
                logged_fail += 1
                audit.log(
                    f"[{stage_label}] Приклад помилки #{logged_fail} (ітерація {idx}): "
                    f"target_h=0x{target_h.hex()} -> «Прообраз не знайдено»",
                    echo=False,
                )

    pct_ok = (success_count / total * 100.0) if total else 0.0
    pct_fail = (fail_count / total * 100.0) if total else 0.0
    audit.log(
        f"[{stage_label}] Пошук завершено за {elapsed:.2f} с: "
        f"успіхів={success_count}/{total} ({pct_ok:.2f}%), "
        f"помилок={fail_count}/{total} ({pct_fail:.2f}%)"
    )
    return success_count, fail_count


def _parse_pow2_label(label: str) -> int:
    text = label.strip()
    if text.startswith("2^"):
        return 1 << int(text[2:])
    return int(text)


def load_csv_table(path: Path) -> dict[tuple[int, int], dict[str, float]]:
    results: dict[tuple[int, int], dict[str, float]] = {}
    if not path.exists():
        return results
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        return results
    l_values = [_parse_pow2_label(col) for col in rows[0][1:]]
    for row in rows[1:]:
        if not row:
            continue
        K = _parse_pow2_label(row[0])
        for L, cell in zip(l_values, row[1:]):
            val_str = cell.strip()
            if val_str and val_str != "N/A":
                p = float(val_str)
                results[(K, L)] = {
                    "success_prob": p,
                    "error_prob": max(0.0, 1.0 - p),
                    "build_time": 0.0,
                    "search_time": 0.0,
                }
    return results


def save_csv_table(
    path: Path,
    k_values: list[int],
    l_values: list[int],
    results: dict[tuple[int, int], dict[str, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = ["K \\ L"] + [_pow2_label(L) for L in l_values]
        writer.writerow(header)
        for K in k_values:
            row = [_pow2_label(K)]
            for L in l_values:
                entry = results.get((K, L))
                if entry is None:
                    row.append("N/A")
                else:
                    row.append(f"{entry['success_prob']:.6f}")
            writer.writerow(row)


def _format_ascii_table(
    title: str,
    k_values: list[int],
    l_values: list[int],
    results: dict[tuple[int, int], dict[str, float]],
) -> str:
    lines = [title, "=" * len(title)]
    col_width = 24
    corner = "K \\ L"
    header = f"{corner:<10}" + "".join(f"{_pow2_label(L):>{col_width}}" for L in l_values)
    lines.append(header)
    lines.append("-" * len(header))

    for K in k_values:
        cells = []
        for L in l_values:
            entry = results.get((K, L))
            if entry is None:
                cells.append(f"{'N/A':>{col_width}}")
            else:
                p_ok = entry["success_prob"] * 100.0
                p_err = entry["error_prob"] * 100.0
                cells.append(f"{p_ok:6.2f}% (err {p_err:5.2f}%)".rjust(col_width))
        lines.append(f"{_pow2_label(K):<10}" + "".join(cells))

    lines.append("")
    lines.append("Деталі часу виконання (с):")
    for K in k_values:
        for L in l_values:
            entry = results.get((K, L))
            if entry is not None:
                lines.append(
                    f"  K={_pow2_label(K)}, L={_pow2_label(L)}: "
                    f"P(успіх)={entry['success_prob']:.6f} ({entry['success_prob'] * 100:.2f}%), "
                    f"побудова={entry['build_time']:.2f} с, пошук={entry['search_time']:.2f} с"
                )
    lines.append("")
    return "\n".join(lines)


def save_summary_txt(
    stage1_results: dict[tuple[int, int], dict[str, float]],
    stage2_results: dict[tuple[int, int], dict[str, float]],
    device_name: str = "OpenCL GPU",
) -> str:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    block1 = _format_ascii_table(
        "Таблиця 1 (Етап 1): Атака Хеллмана за допомогою однієї таблиці передобчислень (3 x 3)",
        STAGE1_K_VALUES,
        STAGE1_L_VALUES,
        stage1_results,
    )
    block2 = _format_ascii_table(
        "Таблиця 2 (Етап 2): Атака Хеллмана за допомогою K таблиць передобчислень (3 x 3)",
        STAGE2_K_VALUES,
        STAGE2_L_VALUES,
        stage2_results,
    )
    full_text = f"Дослідження атаки Хеллмана ({device_name} OpenCL, n = 32 біти, N = {N_EXPERIMENTS})\n\n{block1}\n{block2}"
    SUMMARY_TXT.write_text(full_text, encoding="utf-8")
    return full_text


def run_stage1(
    engine: WindowsOpenCLEngine,
    max_chunk_size: int,
    step_chunk: int,
    bitset_bits: int,
    audit: AuditLogger,
    stage1_results: dict[tuple[int, int], dict[str, float]],
    stage2_results: dict[tuple[int, int], dict[str, float]],
) -> None:
    audit.log("=" * 72)
    audit.log("ЕТАП 1: Атака Хеллмана за допомогою однієї таблиці передобчислень")
    audit.log(
        f"Параметри: K={[_pow2_label(k) for k in STAGE1_K_VALUES]}, "
        f"L={[_pow2_label(l) for l in STAGE1_L_VALUES]}, N={N_EXPERIMENTS}"
    )
    audit.log("=" * 72)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    STAGE1_DETAILS_FILE.write_text(
        "Детальні дані успішних знаходжень прообразу для Етапу 1 (GPU RIPEMD320)\n\n",
        encoding="utf-8",
    )

    for K in STAGE1_K_VALUES:
        for L in STAGE1_L_VALUES:
            label = f"K={_pow2_label(K)} L={_pow2_label(L)}"
            audit.log(f"--- Початок експерименту: {label} ---")

            R = create_redundancy_functions(1, audit)[0]

            t_build = time.perf_counter()
            table = build_table_gpu(
                engine, K, L, R, audit_fn=audit.log, max_chunk_size=max_chunk_size
            )
            build_time = time.perf_counter() - t_build

            messages, full_hashes, targets = generate_target_hashes(N_EXPERIMENTS, audit)

            audit.log(f"[{label}] Старт пошуку прообразів на GPU: N={N_EXPERIMENTS}")
            t_search = time.perf_counter()
            search_results = find_preimages_single_gpu(
                engine, targets, L, R, table, step_chunk=step_chunk, bitset_bits=bitset_bits
            )
            search_time = time.perf_counter() - t_search

            preimages = [res[0] for res in search_results]
            success, fail = _evaluate_results(
                targets, preimages, search_time, audit, label
            )

            append_stage1_attack_detail(
                STAGE1_DETAILS_FILE,
                K,
                L,
                R,
                messages,
                full_hashes,
                targets,
                search_results,
            )
            audit.log(f"[{label}] Детальний приклад атаки збережено у {STAGE1_DETAILS_FILE}")

            stage1_results[(K, L)] = {
                "success_count": float(success),
                "fail_count": float(fail),
                "success_prob": success / N_EXPERIMENTS,
                "error_prob": fail / N_EXPERIMENTS,
                "build_time": build_time,
                "search_time": search_time,
            }

            save_csv_table(STAGE1_CSV, STAGE1_K_VALUES, STAGE1_L_VALUES, stage1_results)
            save_summary_txt(
                stage1_results, stage2_results, device_name=engine.device.name.strip()
            )
            audit.log(f"[{label}] Проміжні результати збережено у {STAGE1_CSV} та {SUMMARY_TXT}")

            del table, messages, full_hashes, targets, search_results, preimages
            gc.collect()


def run_stage2(
    engine: WindowsOpenCLEngine,
    max_chunk_size: int,
    target_batch: int,
    vram_fraction: float,
    bitset_bits: int,
    audit: AuditLogger,
    stage1_results: dict[tuple[int, int], dict[str, float]],
    stage2_results: dict[tuple[int, int], dict[str, float]],
) -> None:
    audit.log("=" * 72)
    audit.log("ЕТАП 2: Атака Хеллмана за допомогою K таблиць передобчислень")
    audit.log(
        f"Параметри: K={[_pow2_label(k) for k in STAGE2_K_VALUES]}, "
        f"L={[_pow2_label(l) for l in STAGE2_L_VALUES]}, N={N_EXPERIMENTS}"
    )
    audit.log("=" * 72)

    for K in STAGE2_K_VALUES:
        for L in STAGE2_L_VALUES:
            label = f"K={_pow2_label(K)} L={_pow2_label(L)}"
            audit.log(f"--- Початок експерименту: {label} ---")

            R_list = create_redundancy_functions(K, audit)

            t_build = time.perf_counter()
            tables = build_multiple_tables_gpu(
                engine,
                K,
                L,
                R_list,
                audit_fn=audit.log,
                max_chains_per_dispatch=max_chunk_size,
            )
            build_time = time.perf_counter() - t_build

            _, _, targets = generate_target_hashes(N_EXPERIMENTS, audit)

            audit.log(f"[{label}] Старт синхронного пошуку прообразів на GPU: N={N_EXPERIMENTS}")
            t_search = time.perf_counter()
            preimages = find_preimages_multi_gpu(
                engine,
                targets,
                L,
                R_list,
                tables,
                audit_fn=audit.log,
                stage_label=label,
                target_batch_size=target_batch,
                vram_fraction=vram_fraction,
                bitset_bits=bitset_bits,
            )
            search_time = time.perf_counter() - t_search

            success, fail = _evaluate_results(
                targets, preimages, search_time, audit, label
            )

            stage2_results[(K, L)] = {
                "success_count": float(success),
                "fail_count": float(fail),
                "success_prob": success / N_EXPERIMENTS,
                "error_prob": fail / N_EXPERIMENTS,
                "build_time": build_time,
                "search_time": search_time,
            }

            save_csv_table(STAGE2_CSV, STAGE2_K_VALUES, STAGE2_L_VALUES, stage2_results)
            save_summary_txt(
                stage1_results, stage2_results, device_name=engine.device.name.strip()
            )
            audit.log(f"[{label}] Проміжні результати збережено у {STAGE2_CSV} та {SUMMARY_TXT}")

            del tables, R_list, targets, preimages
            gc.collect()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Дослідження атаки Хеллмана на GPU (OpenCL)."
    )
    parser.add_argument(
        "--stage",
        choices=("1", "2", "both"),
        default="both",
        help="Який етап запустити: 1 (одна таблиця), 2 (K таблиць) або both (обидва).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Вибір OpenCL GPU за індексом (0, 1, ...) або частиною назви (напр. nvidia, rtx, amd). За замовчуванням обирається дискретна GPU.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Вивести список доступних OpenCL GPU-пристроїв та завершити роботу.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1 << 19,
        help="Максимальна кількість ланцюгів за один запуск GPU-ядра (за замовчуванням 524288).",
    )
    parser.add_argument(
        "--target-batch",
        type=int,
        default=128,
        help="Розмір пакету цільових гешів для Етапу 2 на GPU (за замовчуванням 128).",
    )
    parser.add_argument(
        "--search-step-chunk",
        type=int,
        default=128,
        help="Кількість кроків j за один запуск GPU-ядра пошуку Етапу 1 (за замовчуванням 128).",
    )
    parser.add_argument(
        "--vram-fraction",
        type=float,
        default=0.75,
        help="Частка відеопам'яті GPU для таблиць Етапу 2 (0.1..0.95, за замовчуванням 0.75).",
    )
    parser.add_argument(
        "--bitset-bits",
        type=int,
        default=32,
        help="Максимальний розмір бітсет-фільтра в бітах логарифма (20..32; 32 = 512 МБ, точний 32-біт фільтр).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_devices:
        devices = WindowsOpenCLEngine.list_gpu_devices()
        if not devices:
            print("OpenCL GPU-пристроїв не знайдено.")
            return
        for idx, dev in enumerate(devices):
            kind = "дискретний" if not bool(getattr(dev, "host_unified_memory", True)) else "інтегрований"
            print(
                f"[{idx}] {dev.name.strip()} ({kind}, платформа: {dev.platform.name.strip()}, "
                f"CU={dev.max_compute_units}, VRAM={dev.global_mem_size / (1024**3):.2f} ГБ)"
            )
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    audit = AuditLogger(AUDIT_FILE, append=(args.stage != "both"))
    stage1_results: dict[tuple[int, int], dict[str, float]] = (
        load_csv_table(STAGE1_CSV) if args.stage == "2" else {}
    )
    stage2_results: dict[tuple[int, int], dict[str, float]] = (
        load_csv_table(STAGE2_CSV) if args.stage == "1" else {}
    )

    try:
        audit.log(
            f"Старт дослідження атаки Хеллмана (Windows GPU + RIPEMD320, "
            f"n=32, N={N_EXPERIMENTS}, режим етапів={args.stage}, "
            f"chunk_size={args.chunk_size}, target_batch={args.target_batch}, "
            f"search_step_chunk={args.search_step_chunk}, "
            f"vram_fraction={args.vram_fraction}, bitset_bits={args.bitset_bits})"
        )
        engine = WindowsOpenCLEngine(audit_fn=audit.log, device_filter=args.device)
        t_total = time.perf_counter()

        if args.stage in ("1", "both"):
            run_stage1(
                engine,
                args.chunk_size,
                args.search_step_chunk,
                args.bitset_bits,
                audit,
                stage1_results,
                stage2_results,
            )

        if args.stage in ("2", "both"):
            run_stage2(
                engine,
                args.chunk_size,
                args.target_batch,
                args.vram_fraction,
                args.bitset_bits,
                audit,
                stage1_results,
                stage2_results,
            )

        summary = save_summary_txt(
            stage1_results, stage2_results, device_name=engine.device.name.strip()
        )
        total_elapsed = time.perf_counter() - t_total

        audit.log(f"Дослідження повністю завершено за {total_elapsed:.2f} с.")
        audit.log(f"Результати збережено у каталозі: {RESULTS_DIR.resolve()}")
        print("\n" + summary)
    finally:
        audit.close()


if __name__ == "__main__":
    main()
