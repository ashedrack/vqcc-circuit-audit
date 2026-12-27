"""Assemble the improved portfolio submission.zip once vetting passes.
Layout required: invsqrt.kmb, dqi.kmb, dfthcsos/ at archive root."""
import zipfile, shutil, os, sys

os.chdir("/Users/shed/Desktop/Kaggle-competition")
out = sys.argv[1] if len(sys.argv) > 1 else "submission34.zip"
src_invsqrt = "/tmp/vet34/invsqrt.kmb"
src_dqi = "work33/deployed/dqi.kmb"  # fallback: current deployed unless M28 vetted better
if os.path.exists("/tmp/vet34/dqi_use.kmb"):
    src_dqi = "/tmp/vet34/dqi_use.kmb"
src_chem = "/tmp/vet34/dfthcsos" if os.path.exists("/tmp/vet34/dfthcsos/angle_k_0.kmb") else "work33/deployed/dfthcsos"

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(src_invsqrt, "invsqrt.kmb")
    z.write(src_dqi, "dqi.kmb")
    for f in sorted(os.listdir(src_chem)):
        if f.startswith("angle_k_") and f.endswith(".kmb") or f == "submission.npz":
            z.write(os.path.join(src_chem, f), f"dfthcsos/{f}")
print("wrote", out, "invsqrt:", src_invsqrt, "dqi:", src_dqi, "chem:", src_chem)
