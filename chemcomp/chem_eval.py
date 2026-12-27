"""Chemistry metric evaluation for arbitrary word tables + slack measurement."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "verifiers"))
import numpy as np
import dfthcsos.verify as V

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPLOYED = os.path.join(ROOT, "work33", "deployed", "dfthcsos")

def get_inputs():
    return V.load_inputs(os.path.join(DEPLOYED, "submission.npz"))

def eval_words(words, inputs=None, brot=7):
    inputs = inputs or get_inputs()
    tree = np.load(os.path.join(DEPLOYED, "submission.npz"))["tree_edges"] if "tree_edges" in np.load(os.path.join(DEPLOYED, "submission.npz")) else None
    z = np.load(os.path.join(DEPLOYED, "submission.npz"))
    tree = z["tree_edges"] if "tree_edges" in z else None
    if tree is None:
        # maybe separate file
        import glob
        cands = glob.glob(os.path.join(DEPLOYED, "*tree*"))
        if cands: tree = np.load(cands[0])
    return V.evaluate_words(inputs, words, tree, brot)

if __name__ == "__main__":
    inputs = get_inputs()
    z = np.load(os.path.join(DEPLOYED, "submission.npz"))
    print("npz keys:", list(z.keys()))
    tree = z["tree_edges"] if "tree_edges" in z else None
    print("tree in npz:", None if tree is None else tree.shape)
    rec = np.load(os.path.join(ROOT, "work33", "recovered_words.npy")).astype(np.int64)
    m = V.evaluate_words(inputs, rec, tree, 7)
    print("\nbaseline metrics for deployed words:")
    for kk, vv in m.items():
        print(f"  {kk}: {vv}")
