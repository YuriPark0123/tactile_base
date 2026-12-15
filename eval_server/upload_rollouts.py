import pathlib, shutil, sys
from huggingface_hub import HfApi
api = HfApi(); R = "yrpark/openvitac-openvtla-data"
B = pathlib.Path("/workspace/OpenViTac/eval_result/openpi_dagger")
for d in ["gear_assembly/deploy_gear_assembly_r5", "grasp_chip/r2", "grasp_chip/r1"]:
    src = B / d
    api.upload_large_folder(repo_id=R, repo_type="dataset", folder_path=str(src.parent.parent), allow_patterns=[f"{d}/**"])
    remote = {f for f in api.list_repo_files(R, repo_type="dataset") if f.startswith(d)}
    local = {str(p.relative_to(B)) for p in src.rglob("*") if p.is_file()}
    miss = local - remote
    print(d, "local", len(local), "missing on HF", len(miss), flush=True)
    if not miss:
        shutil.rmtree(src); print("deleted", d, flush=True)
