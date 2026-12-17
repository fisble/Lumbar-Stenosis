"""audit_selection.py - answer 'does this old script choose its checkpoint on the test set?' in one minute.
Usage: python audit_selection.py path/to/old_train_script.py [more.py ...]
Prints every torch.save / best-metric update with its surrounding lines, and every place the test loader is used,
and flags any selection (torch.save or 'best' update) that sits in the same loop as a test-set evaluation."""
import re, sys

for path in sys.argv[1:]:
    src = open(path, encoding="utf-8", errors="ignore").read().splitlines()
    print(f"\n===== {path} =====")
    hits = [i for i, l in enumerate(src) if re.search(r"torch\.save|[<>]\s*best", l)]          # real selection points
    tests = [i for i, l in enumerate(src)
             if re.search(r"test_?(loader|ds|data|rec)", l, re.I)
             and not re.search(r"DataLoader\(|Dataset\(|split_records|test_ds\.|\.transform", l)]  # uses, not definitions
    for i in hits:
        print(f"-- selection at line {i+1}:")
        for j in range(max(0, i - 6), min(len(src), i + 2)):
            print(f"   {j+1:4d}| {src[j]}")
    print(f"-- lines mentioning the test set: {[t+1 for t in tests]}")
    risky = [i + 1 for i in hits for t in tests if 0 < i - t <= 12]
    print("!! CHECK: selection within 12 lines AFTER a test-set use at lines", sorted(set(risky))
          if risky else "none found by the heuristic (still read the lines above)")
