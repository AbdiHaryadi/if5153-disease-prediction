import json
import os
import random
import time

import pandas as pd
from tqdm import tqdm

from app import App, CustomApp
from io_handler import IOHandler
from llm import LLM, ask_symptom_occurence
from utils import load_doc_df, load_entities_dict


class ExperimentIOHandler(IOHandler):
    def __init__(
            self,
            llm: LLM,
            complaint: str,
            yes_prob: float = 0.5,
            seed: int = 120,
    ):
        self.llm = llm
        self.complaint = complaint
        self.yes_prob = yes_prob
        self.seed = seed
        self.step = 0

        self.diseases: list[str] = []
        self.symptom_occurence_history = []

        self.start_time: float | None = None
        self.finish_timestamp = -1.0

    def ask_complaint(self) -> str:
        self.step += 1
        self.start_time = time.time()
        answer = self.complaint
        return answer

    def get_duration(self):
        assert self.start_time is not None
        return time.time() - self.start_time

    def ask_symptom_occurence(self, symptom_name: str) -> bool:
        self.step += 1
        timestamp = self.get_duration()
        raw_answer = ask_symptom_occurence(self.llm, self.complaint, symptom_name)
        llm_duration = self.get_duration() - timestamp
        doubt = False
        expected_answer = True
        if raw_answer == "YA":
            answer = True
        elif raw_answer == "TIDAK":
            answer = False
        else:
            doubt = True
            if raw_answer != "?":
                expected_answer = False
            u = random.Random(f"{self.complaint}_{symptom_name}_{self.seed}").random()
            answer = u < self.yes_prob
        self.symptom_occurence_history.append([
            {
                "symptom": symptom_name,
                "answer": answer,
                "raw_answer": raw_answer,
                "expected_answer": expected_answer,
                "doubt": doubt,
                "timestamp": timestamp,
                "llm_duration": llm_duration,
            }
        ])
        return answer

    def tell_diseases(self, diseases: list[str]) -> None:
        self.diseases = diseases
        self.finish_timestamp = self.get_duration()

    def get_steps(self):
        return self.step

    def get_summary(self):
        return {
            "complaint": self.complaint,
            "seed": self.seed,
            "yes_prob_when_unanswerable": self.yes_prob,
            "symptom_history": self.symptom_occurence_history,
            "steps": self.step,
            "diseases": self.diseases,
            "duration": self.finish_timestamp,
        }


if __name__ == "__main__":
    val_df = pd.read_csv("data/complaints_data_val.csv")
    assert len(val_df[val_df["diskusi-id"].isna()]) == 0
    assert len(val_df[val_df["member-topic-content"].isna()]) == 0

    doc_df = load_doc_df(os.environ["DATA_PATH"])
    entities = load_entities_dict(os.environ["ENTITY_PATH"])
    llm = LLM()

    val_df = val_df.head(62)
    val_df = val_df.iloc[9:]
    for _, row in tqdm(val_df.iterrows(), total=len(val_df)):
        print()
        diskusi_id = row["diskusi-id"]
        complaint = row["member-topic-content"]
        io_handler = ExperimentIOHandler(
            llm=LLM(),
            complaint=complaint,
        )
        app = CustomApp(doc_df, entities, use_ner=False, io_handler=io_handler)
        app.start()
        with open(f"results/chatbot-custom/{diskusi_id}.json", mode="w") as fp:
            print(json.dump(io_handler.get_summary(), fp, indent=2))
