"""Compare a freshly written JSON file with the stored one, value by value.
usage: python compare_json.py <stored.json> <new.json> [rel_tol=1e-9] [abs_tol=1e-12]
Exit status 0 if every number agrees within max(rel_tol*|stored|, abs_tol) and all other values are equal."""
import json, sys, math


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, p + "/" + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, p + "[%d]" % i)
    else:
        yield p, x


def main(a, b, rtol=1e-9, atol=1e-12):
    A, B = dict(flat(json.load(open(a)))), dict(flat(json.load(open(b))))
    bad = []
    for k in sorted(set(A) | set(B)):
        x, y = A.get(k, "<missing>"), B.get(k, "<missing>")
        num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        if num(x) and num(y):
            if math.isnan(x) and math.isnan(y):
                continue
            if abs(x - y) > max(rtol * abs(x), atol):
                bad.append((k, x, y))
        elif x != y:
            bad.append((k, x, y))
    name = b.split("/")[-1]
    if bad:
        print("DIFFERS  %s: %d of %d values, e.g. %s" % (name, len(bad), len(A), bad[:3]))
        return 1
    print("MATCH    %s: %d values" % (name, len(A)))
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(main(args[0], args[1], *(float(v) for v in args[2:4])))
