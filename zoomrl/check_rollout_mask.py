"""Audit dialogue boundaries on a real group, using only the processor. No gradients."""
import json
import os
from pathlib import Path
from transformers import AutoProcessor
from zoomrl import rollout as ro, real


def main():
    p = AutoProcessor.from_pretrained(os.environ["MODEL_PATH"], local_files_only=True)
    tok = p.tokenizer
    rows = ro.get_rows()
    records = list(map(json.loads,(ro.RUN/"predictions.jsonl").read_text().splitlines()))
    groups = []
    def prompt_ids(h):
        return p.apply_chat_template(h,tools=real.TOOLS["box"],tokenize=True,add_generation_prompt=True,
                                     return_dict=True,return_tensors="pt")["input_ids"][0].tolist()

    for n in [3,23,38]:
        task = rows[n-1]
        with ro.load_image(task) as full:
            for r in records[(n-1)*6:(n-1)*6+ro.G]:
                assert task["sample_id"]==r["id"] and r["mode"]=="box"
                history = real.prompt(real.resize(full,384),task["question"],"box")
                prefix = prompt_ids(history)
                call = real.add_crop(history,full,"box",r["call"]["args"])
                assert call["crop_sha256"]==r["call"]["crop_sha256"]
                context = prompt_ids(history)
                a,b = r["turns"]
                assert a["eos"] and len(prefix)==a["input_tokens"] and len(context)==b["input_tokens"]
                action = tok.encode(a["text"],add_special_tokens=False)
                answer = tok.encode(b["text"],add_special_tokens=False)
                boundary = len(prefix)+len(action)
                assert context[:len(prefix)]==prefix
                same = context[len(prefix):boundary]==action
                stop = tok.convert_ids_to_tokens(context[boundary]) if same else None
                assert len(action)+1==a["generated"] and len(answer)+int(b["eos"])==b["generated"]
                spans = [len(prefix),a["generated"],len(context)-len(prefix)-a["generated"],b["generated"]]
                groups.append(dict(n=n,draw=r["draw"]+1,spans=spans,same=same,stop=stop))
    print(json.dumps(groups,separators=(",",":")))


if __name__=="__main__":
    main()
