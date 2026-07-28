def llama2_accessory_batch_inference(model_dict, input_queries, imgs, args):
    model = model_dict["model"]
    outputs = []

    for query, img in zip(input_queries, imgs):
        if img.mode != "RGB":
            img = img.convert("RGB")

        qas = [[query, None]]

        response = model.generate_response(
            qas,
            img,
            max_gen_len=getattr(args, "num_gen_token", 64),
            temperature=getattr(args, "temperature", 0.1),
            top_p=getattr(args, "top_p", 0.9),
            seed=0,
        )

        if isinstance(response, list):
            response = response[0]

        outputs.append(str(response).strip())

    return outputs

