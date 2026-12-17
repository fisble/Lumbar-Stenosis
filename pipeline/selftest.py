import numpy as np
from sklearn.metrics import f1_score, confusion_matrix
from metrics import metrics
rng = np.random.RandomState(0)
# 1) random predictions vs sklearn
y = rng.choice(4, 500, p=[.6,.2,.12,.08]); p = np.where(rng.rand(500) < .5, y, rng.choice(4, 500))
C = confusion_matrix(y, p, labels=range(4)); m = metrics(C)
assert abs(m["macro_f1"] - f1_score(y, p, average="macro")) < 1e-12
for k, f in enumerate(f1_score(y, p, average=None)): assert abs(m[f"f1_G{k}"] - f) < 1e-12
assert abs(m["acc"] - (y == p).mean()) < 1e-12
assert abs(m["swmm"] - (1 - np.abs(y - p).mean() / 3)) < 1e-12
print("sklearn agreement OK")
# 2) always-Normal on the paper's test set (185/57/25/15): the plan quotes 0.820 and 0.375
C = np.zeros((4, 4)); C[:, 0] = [185, 57, 25, 15]; m = metrics(C)
print(f"always-Normal: SWMM {m['swmm']:.3f} (plan: 0.820)  macro-SWMM {m['macro_swmm']:.3f} (plan: 0.375)")
assert round(m["swmm"], 3) == 0.820 and round(m["macro_swmm"], 3) == 0.375
# 3) worked example from the paper text: 10 samples, 7 right, two off by 1, one off by 3
C = np.zeros((4, 4)); C[0, 0] = 7; C[0, 1] = 2; C[0, 3] = 1
assert round(metrics(C)["swmm"], 2) == 0.83
# 4) paper's ResNet-50 matrix reproduces Table III
R = np.array([[165,16,4,0],[27,19,11,0],[9,1,10,5],[1,0,4,10]]); m = metrics(R)
print(f"ResNet-50 matrix: macroF1 {m['macro_f1']:.3f} (Table III 0.575) acc {m['acc']:.3f} (0.723); errors d1/d2/d3 = {m['err_d1']:.0f}/{m['err_d2']:.0f}/{m['err_d3']:.0f} (64/13/1)")
print("ALL SELF-TESTS PASSED")
