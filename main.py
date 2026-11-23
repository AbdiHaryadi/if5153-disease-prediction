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
            io_handler: IOHandler,
    ):
        self.retriever = retriever
        self.symptom_presences = symptom_presences
        self.io_handler = io_handler

    def make_ask_response(self, symptom_name: str):
        return AskSymptomOccurence(self, symptom_name, self.io_handler)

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

        return DiseasePrediction(retriever_diseases, self.io_handler)

class AskSymptomOccurence(Response):
    def __init__(
            self,
            session: Session,
            asked_symptom: str,
            io_handler: IOHandler
    ):
        self.session = session
        self.asked_symptom = asked_symptom
        self.io_handler = io_handler

    def handle(self) -> Response | None:
        occured = self.io_handler.ask_symptom_occurence(self.asked_symptom)

        self.session.symptom_presences[self.asked_symptom] = occured
        return self.session.make_response()

class DiseasePrediction(Response):
    def __init__(self, diseases: list[RetrieverDisease], io_handler: IOHandler):
        self.diseases = diseases
        self.io_handler = io_handler

    def handle(self):
        self.io_handler.tell_diseases([d.name for d in self.diseases])

class IOHandler:
    def ask_complaint(self) -> str:
        raise NotImplementedError

    def ask_symptom_occurence(self, symptom_name: str) -> bool:
        raise NotImplementedError

    def tell_diseases(self, diseases: list[str]) -> None:
        raise NotImplementedError

class StandardIOHandler(IOHandler):
    def ask_complaint(self) -> str:
        return input("Masukkan komplain: ")

    def ask_symptom_occurence(self, asked_symptom: str) -> bool:
        occured_input = ""
        while occured_input != "y" and occured_input != "t":
            occured_input = input(f"{asked_symptom}? (y/t) ")
        return occured_input == "y"

    def tell_diseases(self, diseases: list[str]) -> None:
        print(f"Prediksi: ({len(diseases)})")
        for d in diseases:
            print(f"- {d}")

class App:
    def __init__(
            self,
            doc_df: pd.DataFrame,
            entities: dict,
            use_ner: bool = True,
            io_handler: IOHandler | None = None,
    ):
        self.retriever = Retriever(doc_df, entities)
        self.ner = NER() if use_ner else None
        if io_handler is None:
            self.io_handler = StandardIOHandler()
        else:
            self.io_handler = io_handler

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
            self.io_handler,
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
        complaint = self.io_handler.ask_complaint()
        response = app.tell(complaint)
        while response is not None:
            response = response.handle()

if __name__ == "__main__":
    doc_df = load_doc_df(os.environ["DATA_PATH"])
    entities = load_entities_dict(os.environ["ENTITY_PATH"])
    app = App(doc_df, entities, use_ner=False, io_handler=StandardIOHandler())
    app.start()
