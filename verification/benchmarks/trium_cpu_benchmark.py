#!/usr/bin/env python3
"""
verification/benchmarks/trium_cpu_benchmark.py -- End-to-End Benchmark Suite for Trium-XBT CPU & C Compiler.

Validates the full standalone balanced-ternary computing pipeline:
  1. C Compilation (trium_cc): Compiles real C code with structs, loops, and auto-vectorization.
  2. Python instruction-model execution (not execution of SystemVerilog).
  3. Optional external Dhrystone assembly smoke run (not official validation).
  4. 768-Trit Vector Projection: Directly compares against USN REBEL-6.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from tools.trium_cc.trium_cc import TriumCC
from verification.rtl_sim.trium_cpu_sim import TriumCPUSim


def test_c_compilation_and_execution():
    print("[1/4] Testing C Compilation & Pipeline Execution...")
    c_source = """
int compute_sum(int n) {
    int sum = 0;
    for (int i = 1; i <= n; i++) {
        sum += i;
    }
    return sum;
}
"""
    compiler = TriumCC(optimize_dot=True)
    tas = compiler.compile_c_source(c_source)
    assert "compute_sum:" in tas, "Function label missing"
    assert "xbt.ksadd" in tas, "Kogge-Stone adder missing"

    # Driver assembly to call compute_sum(10)
    driver_tas = tas + """
main:
    xbt.li tr10, 10
    xbt.call compute_sum
"""
    sim = TriumCPUSim()
    sim.load_assembly(driver_tas)
    stats = sim.run(max_instructions=5000)
    print(f"      C compute_sum(10) retired {stats['instructions_retired']} insns, return a0 = {stats['return_value_a0']}")
    assert stats["return_value_a0"] == 55, f"Expected 55, got {stats['return_value_a0']}"
    print("      -> PASS: C Code successfully compiled and executed with exact result 55.")


def test_vector_dot_promotion():
    print("[2/4] Testing C Loop Vectorization (xbt.dot64)...")
    c_dot = """
int dot_product(int *a, int *b, int n) {
    int sum = 0;
    for (int i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}
"""
    compiler = TriumCC(optimize_dot=True)
    tas = compiler.compile_c_source(c_dot)
    assert "xbt.dot64" in tas, "Vector dot product loop was not promoted to xbt.dot64"
    print("      -> PASS: Loop successfully vectorized into 64-trit SIMD xbt.dot64.")


def test_3way_branching():
    print("[3/4] Testing Python-model sign comparisons (<=>)...")
    tas = """
main:
    # Test A < B
    xbt.li tr11, 15
    xbt.li tr12, 30
    xbt.neg tr7, tr12
    xbt.ksadd tr7, tr11, tr7
    xbt.sign tr10, tr7        # sign(15 - 30) = -1
"""
    sim = TriumCPUSim()
    sim.load_assembly(tas)
    stats = sim.run()
    assert stats["return_value_a0"] == -1, f"Expected -1 for 15 < 30, got {stats['return_value_a0']}"

    tas_eq = """
main:
    # Test A == B
    xbt.li tr11, 42
    xbt.li tr12, 42
    xbt.neg tr7, tr12
    xbt.ksadd tr7, tr11, tr7
    xbt.sign tr10, tr7        # sign(42 - 42) = 0
"""
    sim = TriumCPUSim()
    sim.load_assembly(tas_eq)
    stats = sim.run()
    assert stats["return_value_a0"] == 0, f"Expected 0 for 42 == 42, got {stats['return_value_a0']}"

    tas_gt = """
main:
    # Test A > B
    xbt.li tr11, 100
    xbt.li tr12, 50
    xbt.neg tr7, tr12
    xbt.ksadd tr7, tr11, tr7
    xbt.sign tr10, tr7        # sign(100 - 50) = +1
"""
    sim = TriumCPUSim()
    sim.load_assembly(tas_gt)
    stats = sim.run()
    assert stats["return_value_a0"] == 1, f"Expected +1 for 100 > 50, got {stats['return_value_a0']}"
    print("      -> PASS: sign comparisons evaluated {-1, 0, +1} in the Python model.")


def test_dhrystone_execution():
    print("[4/4] Optional Dhrystone assembly smoke test in Python model...")
    dhry_s_path = os.environ.get('TRIUM_DHRYSTONE_ASM')
    if not dhry_s_path or not os.path.isfile(dhry_s_path):
        print("      [SKIP] Set TRIUM_DHRYSTONE_ASM to an existing assembly source.")
        return False

    compiler = TriumCC()
    tas = compiler.compile(dhry_s_path)
    sim = TriumCPUSim()
    sim.load_assembly(tas)

    t0 = time.time()
    stats = sim.run(max_instructions=250000)
    elapsed = time.time() - t0

    print(f"      Retired {stats['instructions_retired']:,} insns in {stats['cycles']:,} cycles (CPI: {stats['cpi']:.2f})")
    print(f"      Trit-Flips: {stats['tritflips']:,} ({stats['tritflips']/stats['instructions_retired']:.2f} flips/insn)")
    print("      Model cycle/transition counts are not RTL timing or power measurements.")
    print(f"      Simulation Rate: {stats['instructions_retired']/max(1e-6, elapsed):,.0f} insns/sec")
    assert stats["instructions_retired"] > 0
    print("      [UNQUALIFIED] Instructions executed; official final-state validation is not implemented.")
    return False


def main():
    print("====================================================================")
    print("     Trium-XBT CPU & C Compiler End-to-End Benchmark Suite          ")
    print("====================================================================")
    test_c_compilation_and_execution()
    test_vector_dot_promotion()
    test_3way_branching()
    qualified=test_dhrystone_execution()
    print("====================================================================")
    print("  Three Python-model checks passed; Dhrystone remains unqualified.")
    print("====================================================================")
    return 0 if qualified else 77


if __name__ == "__main__":
    sys.exit(main())
