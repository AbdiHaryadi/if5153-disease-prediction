import os

import pandas as pd

from ner import NER
from retriever import Retriever, RetrieverDisease, RetrieverSymptomInput
from utils import load_doc_df, load_entities_dict

class Response:
    def handle(self) -> Response | None:
        raise NotImplementedError

class Session:
    def __init__(
            self,
            retriever: Retriever,
            symptom_presences: dict[str, bool | None],
            input_handler: InputHandler,
    ):
        self.retriever = retriever
        self.symptom_presences = symptom_presences
        self.input_handler = input_handler

    def make_ask_response(self, symptom_name: str):
        return AskSymptomOccurence(self, symptom_name, self.input_handler)

    def make_response(self) -> Response:
        for s, presence in self.symptom_presences.items():
            if presence is None:
                return self.make_ask_response(s)

        retriever_symptoms = [
            RetrieverSymptomInput(name=name, present=present)
            for name, present in self.symptom_presences.items()
            if present is not None
        ]
        retriever_diseases = self.retriever.retrieve_diseases_from_symptoms(
            retriever_symptoms
        )
        for d in retriever_diseases:
            for s in d.get_symptoms():
                if s not in self.symptom_presences:
                    self.symptom_presences[s] = None

        for s, presence in self.symptom_presences.items():
            if presence is None:
                return self.make_ask_response(s)

        return DiseasePrediction(retriever_diseases)

class AskSymptomOccurence(Response):
    def __init__(
            self,
            session: Session,
            asked_symptom: str,
            input_handler: InputHandler
    ):
        self.session = session
        self.asked_symptom = asked_symptom
        self.input_handler = input_handler

    def handle(self) -> Response | None:
        occured = self.input_handler.ask_symptom_occurence(self.asked_symptom)

        self.session.symptom_presences[self.asked_symptom] = occured
        return self.session.make_response()

class DiseasePrediction(Response):
    def __init__(self, diseases: list[RetrieverDisease]):
        self.diseases = diseases

    def handle(self):
        print(f"Prediksi: ({len(self.diseases)})")
        for d in self.diseases:
            print(f"- {d.name}")

class InputHandler:
    def ask_complaint(self) -> str:
        raise NotImplementedError

    def ask_symptom_occurence(self, symptom_name: str) -> bool:
        raise NotImplementedError

class StandardInputHandler(InputHandler):
    def ask_complaint(self) -> str:
        return input("Masukkan komplain: ")

    def ask_symptom_occurence(self, asked_symptom: str) -> bool:
        occured_input = ""
        while occured_input != "y" and occured_input != "t":
            occured_input = input(f"{asked_symptom}? (y/t) ")
        return occured_input == "y"

class App:
    def __init__(
            self,
            doc_df: pd.DataFrame,
            entities: dict,
            use_ner: bool = True,
            input_handler: InputHandler | None = None,
    ):
        self.retriever = Retriever(doc_df, entities)
        self.ner = NER() if use_ner else None
        if input_handler is None:
            self.input_handler = StandardInputHandler()
        else:
            self.input_handler = input_handler

    def tell(self, complaint: str) -> Response:
        symptom_presences: dict[str, bool | None] = {}
        if self.ner is None:
            symptom_presences = self.init_symptom_presences_with_retriever(complaint)
        else:
            symptom_presences = self.init_symptom_presences_with_ner(complaint)
        return self.make_session(symptom_presences).make_response()

    def make_session(self, symptom_presences: dict[str, bool | None]):
        return Session(
            self.retriever,
            symptom_presences,
            self.input_handler,
        )

    def init_symptom_presences_with_retriever(self, complaint: str):
        retriever_diseases = self.retriever.retrieve_diseases_from_text(
            complaint
        )
        symptom_presences: dict[str, bool | None] = {}
        for d in retriever_diseases:
            for s in d.get_symptoms():
                if s not in symptom_presences:
                    symptom_presences[s] = None
        return symptom_presences

    def init_symptom_presences_with_ner(self, complaint: str):
        assert self.ner is not None
        symptoms: list[str] = self.ner.extract_symptom_entities(complaint)
        symptom_presences: dict[str, bool | None] = {}
        for s in symptoms:
            symptom_presences[s] = True
        return symptom_presences

    def start(self):
        complaint = self.input_handler.ask_complaint()
        response = app.tell(complaint)
        while response is not None:
            response = response.handle()

if __name__ == "__main__":
    doc_df = load_doc_df(os.environ["DATA_PATH"])
    entities = load_entities_dict(os.environ["ENTITY_PATH"])
    app = App(doc_df, entities, use_ner=False, input_handler=StandardInputHandler())
    app.start()
