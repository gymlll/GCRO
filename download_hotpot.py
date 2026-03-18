from datasets import load_dataset
import json
import os

dataset = load_dataset("hotpot_qa", "distractor")

dev = dataset["validation"]

os.makedirs("data/hotpotqa", exist_ok=True)

with open("data/hotpotqa/hotpot_dev_distractor_v1.json", "w") as f:
    json.dump(dev.to_list(), f)
