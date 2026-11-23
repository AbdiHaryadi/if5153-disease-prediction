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
