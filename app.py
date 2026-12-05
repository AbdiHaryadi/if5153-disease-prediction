import pandas as pd

from io_handler import IOHandler, StandardIOHandler
from ner import NER
from retriever import Retriever, RetrieverDisease, RetrieverSymptomInput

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

class CustomSession(Session):
    def __init__(
            self,
            retriever: Retriever,
            symptom_presences: dict[str, bool | None],
            io_handler: IOHandler,
            no_streak_for_reset: int = 3,
    ):
        super().__init__(retriever, symptom_presences, io_handler)
        self.no_streak_for_reset = no_streak_for_reset
        self.current_no_streak = 0
        self.processed_no_symptoms: list[str] = []

    def make_response(self):
        self.update_no_streak()
        if self.current_no_streak == self.no_streak_for_reset:
            self.remove_unasked_symptoms()
        return super().make_response()

    def remove_unasked_symptoms(self):
        new_symptom_presences: dict[str, bool | None] = {
            s: presence
            for s, presence in self.symptom_presences.items()
            if presence is not None
        }
        self.symptom_presences = new_symptom_presences

    def update_no_streak(self):
        answered_no = False
        for s, presence in self.symptom_presences.items():
            if presence is False and s not in self.processed_no_symptoms:
                answered_no = True
                self.processed_no_symptoms.append(s)
                break

        if answered_no:
            self.current_no_streak += 1
        else:
            self.current_no_streak = 0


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
        response = self.tell(complaint)
        while response is not None:
            response = response.handle()

class CustomApp(App):
    def __init__(
            self,
            doc_df: pd.DataFrame,
            entities: dict,
            use_ner: bool = True,
            io_handler: IOHandler | None = None,
            no_streak_for_reset: int = 3,
    ):
        super().__init__(doc_df, entities, use_ner, io_handler)
        self.no_streak_for_reset = no_streak_for_reset

    def make_session(self, symptom_presences: dict[str, bool | None]):
        return CustomSession(
            self.retriever,
            symptom_presences,
            self.io_handler,
            self.no_streak_for_reset,
        )
