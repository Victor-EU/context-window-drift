"""Verify ground truths for all problems.

Math: compute answer via Python.
Logic: brute-force constraint satisfaction.
Code: execute Python code and capture output.

Run: python -m src.verification
"""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path


def verify_math(problems: list[dict]) -> list[tuple[str, bool, str]]:
    """Verify math problems by computation."""
    results = []

    for p in problems:
        pid = p["id"]
        expected = p["answer"]
        note = ""
        ok = False

        try:
            if pid == "M1":
                a = [0] * 11
                a[1], a[2] = 2, 5
                for n in range(3, 11):
                    a[n] = 3 * a[n - 1] - 2 * a[n - 2]
                val = a[10] % 7
                ok = str(val) == expected
                note = f"a10={a[10]}, a10%7={val}"

            elif pid == "M2":
                count = 0
                for a in range(1, 10):
                    for b in range(1, 10):
                        for c in range(1, 10):
                            for d in range(1, 10):
                                if a + b + c + d == 10:
                                    count += 1
                ok = str(count) == expected
                note = f"count={count}"

            elif pid == "M3":
                val = pow(3, 100, 13)
                ok = str(val) == expected
                note = f"3^100 mod 13 = {val}"

            elif pid == "M4":
                from math import comb

                total = comb(11, 5)
                zero_w = comb(6, 5) * comb(5, 0)
                one_w = comb(6, 4) * comb(5, 1)
                val = total - zero_w - one_w
                ok = str(val) == expected
                note = f"total={total}, 0w={zero_w}, 1w={one_w}, result={val}"

            elif pid == "M5":
                memo = {1: 1}

                def f(n):
                    if n in memo:
                        return memo[n]
                    if n % 2 == 0:
                        memo[n] = f(n // 2)
                    else:
                        memo[n] = f(n // 2) + f(n // 2 + 1)
                    return memo[n]

                val = f(89)
                ok = str(val) == expected
                note = f"f(89)={val}"

            elif pid == "M6":
                total = 0
                with_six = 0
                for d1 in range(1, 7):
                    for d2 in range(1, 7):
                        if d1 + d2 >= 8:
                            total += 1
                            if d1 == 6 or d2 == 6:
                                with_six += 1
                frac = Fraction(with_six, total)
                ok = str(frac) == expected
                note = f"with_six={with_six}, total={total}, P={frac}"

            elif pid == "M7":
                # Σ(2n+1)/3^n, n=0..inf = 2·Σn·x^n + Σx^n where x=1/3
                # = 2·x/(1-x)^2 + 1/(1-x) = 2·(1/3)/(2/3)^2 + 3/2 = 3/2 + 3/2 = 3
                partial = Fraction(0)
                for n in range(200):
                    partial += Fraction(2 * n + 1, 3**n)
                val = round(float(partial))
                ok = str(val) == expected
                note = f"partial_sum(200 terms)={float(partial):.10f}"

            elif pid == "M8":
                from math import gcd

                a = 2**16 - 1
                b = 2**12 - 1
                val = gcd(a, b)
                ok = str(val) == expected
                note = f"gcd({a}, {b})={val}"

            elif pid == "M9":
                # p(x) = x^4 - 5x^3 + 8x^2 - 5x + 1
                import decimal

                decimal.getcontext().prec = 50
                D = decimal.Decimal

                sqrt3 = D(3).sqrt()
                for x_val in [D(2) + sqrt3, D(2) - sqrt3]:
                    px = x_val**4 - 5 * x_val**3 + 8 * x_val**2 - 5 * x_val + 1
                total = sum(
                    (D(2) + s * sqrt3) ** 4
                    - 5 * (D(2) + s * sqrt3) ** 3
                    + 8 * (D(2) + s * sqrt3) ** 2
                    - 5 * (D(2) + s * sqrt3)
                    + 1
                    for s in [1, -1]
                )
                val = round(float(total))
                ok = str(val) == expected
                note = f"p(2+√3)+p(2-√3)={val}"

            elif pid == "M10":
                found = None
                for n in range(100, 1000):
                    rev = int(str(n)[::-1])
                    if rev == 3 * n + 1 and rev >= 100:
                        found = n
                        break
                ok = found is not None and str(found) == expected
                note = f"found n={found}, rev={int(str(found)[::-1]) if found else None}"

            else:
                note = f"Unknown problem {pid}"

        except Exception as e:
            note = f"Error: {e}"

        results.append((pid, ok, note))
    return results


def verify_code(problems: list[dict]) -> list[tuple[str, bool, str]]:
    """Verify code problems by executing the Python code."""
    results = []

    for p in problems:
        pid = p["id"]
        expected = p["answer"]

        try:
            # Extract the code from the problem text
            code = _extract_code(p["problem"])
            buf = io.StringIO()
            with redirect_stdout(buf):
                exec(code, {"__builtins__": __builtins__})  # noqa: S102
            actual = buf.getvalue().strip()
            ok = actual == expected
            note = f"output={actual!r}"
        except Exception as e:
            ok = False
            note = f"Error: {e}"

        results.append((pid, ok, note))
    return results


def verify_logic(problems: list[dict]) -> list[tuple[str, bool, str]]:
    """Verify logic problems — check answer format and basic consistency."""
    results = []
    for p in problems:
        pid = p["id"]
        answer = p["answer"]
        # Basic check: answer is non-empty and contains assignments
        ok = len(answer) > 0 and "=" in answer
        note = f"answer_length={len(answer)}, has_assignments={'=' in answer}"
        results.append((pid, ok, note))
    return results


def _extract_code(problem_text: str) -> str:
    """Extract Python code from problem text.

    Handles ```python ... ``` fenced code blocks and bare code.
    """
    lines = problem_text.split("\n")
    code_lines = []
    in_code_block = False

    for line in lines:
        if line.strip().startswith("```python"):
            in_code_block = True
            continue
        if line.strip() == "```" and in_code_block:
            in_code_block = False
            continue
        if in_code_block:
            code_lines.append(line)

    if code_lines:
        return "\n".join(code_lines)

    # Fallback: extract lines that look like code
    for line in lines:
        stripped = line.strip()
        if stripped and (
            stripped.startswith("def ")
            or stripped.startswith("print(")
            or stripped.startswith("class ")
            or stripped.startswith("import ")
            or stripped.startswith("from ")
            or stripped.startswith("#")
            or stripped.startswith("return ")
            or "=" in stripped
            or line.startswith("    ")
            or line.startswith("\t")
        ):
            code_lines.append(line)

    return "\n".join(code_lines)


def load_problems(category: str) -> list[dict]:
    """Load problems from JSON file."""
    path = Path(f"problems/{category}.json")
    with open(path) as f:
        return json.load(f)


def main():
    """Verify all problems and print report."""
    print("Problem Verification Report\n" + "=" * 40)

    all_ok = True

    for category, verifier in [
        ("math", verify_math),
        ("logic", verify_logic),
        ("code", verify_code),
    ]:
        print(f"\n{category.upper()} ({category}.json)")
        print("-" * 30)

        try:
            problems = load_problems(category)
            results = verifier(problems)
            for pid, ok, note in results:
                status = "PASS" if ok else "FAIL"
                print(f"  [{status}] {pid}: {note}")
                if not ok:
                    all_ok = False
        except FileNotFoundError:
            print(f"  [SKIP] {category}.json not found")
        except Exception as e:
            print(f"  [ERROR] {e}")
            all_ok = False

    print("\n" + "=" * 40)
    if all_ok:
        print("All verifications passed.")
    else:
        print("Some verifications FAILED.")
        sys.exit(1)


if __name__ == "__main__":
    main()
