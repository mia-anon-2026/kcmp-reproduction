import json
import time
from pathlib import Path
from tqdm import tqdm

from infer_utili.data_utili import get_data, save_json, format_elapsed_time
from infer_utili.sam_utli import get_SAM_model, SAM_inference, clean_description


def main():
    data_name = "img_Flickr"
    gpu_id = 0

    input_json = Path("ObjColor_exp/img_analysis_res/img_Flickr_by_gpt-4o-mini/res.json")
    output_dir = Path("ObjColor_exp/img_analysis_res/img_Flickr_by_gpt-4o-mini_withSAM")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = output_dir / "res.json"

    used_dataset, dataset_length = get_data(data_name)
    result = json.load(open(input_json))

    grounding_model, sam2_model, sam2_predictor = get_SAM_model(gpu_id)

    start_time = time.time()
    merged_result = []

    for sample_id in tqdm(range(dataset_length)):
        current_image = used_dataset[sample_id]["image"]
        row = result[sample_id].copy()

        object_name_refined = clean_description(row.get("object_name", ""))
        sam_result = []

        if object_name_refined:
            for obj in object_name_refined.split(","):
                obj = obj.strip().replace(".", "")
                if not obj:
                    continue
                try:
                    one_obj_res = SAM_inference(
                        sam2_predictor=sam2_predictor,
                        grounding_model=grounding_model,
                        here_image=current_image,
                        obj_name=obj,
                    )
                    if one_obj_res:
                        sam_result.extend(one_obj_res)
                except Exception:
                    pass

        row["sam_result"] = sam_result if sam_result else None
        merged_result.append(row)
        save_json(output_json, merged_result)

    elapsed = format_elapsed_time(start_time)
    print(f"[INFO] Done. {elapsed}. Saved to {output_json}")


if __name__ == "__main__":
    main()
