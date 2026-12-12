from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

class LLM:
    def __init__(self):
        MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            device_map="auto",
            dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        )

        generation_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256,
            do_sample=False,          # deterministic output (greedy decoding)
            return_full_text=False,   # return only the generated text, not the prompt
        )

        self.llm = ChatHuggingFace(llm=HuggingFacePipeline(pipeline=generation_pipeline))
        self.device = DEVICE

    def invoke(self, x: str):
        return str(self.llm.invoke(x).content)

def ask_symptom_occurence(llm: LLM, complaint: str, asked_symptom: str):
    prompt = "Kamu adalah pasien yang memiliki keluhan berikut:" + "\n"
    prompt += complaint + "\n\n"
    prompt += f"Dokter kemudian bertanya, \"Apakah kamu memiliki gejala \'{asked_symptom}\'?\"" + "\n"
    prompt += "Jawablah hanya dengan respons \"YA\", \"TIDAK\", atau \"?\", tanpa tanda petik." + "\n\n"
    prompt += "Jawab (YA/TIDAK/?): "

    result = llm.invoke(prompt).strip()
    return result

def ask_disease_relevance(llm: LLM, complaint: str, disease_list: list[str]):
    disease_list = sorted(disease_list)
    prompt = "Kamu adalah dokter yang mendengarkan keluhan pasien sebagai berikut:" + "\n"
    prompt += complaint + "\n\n"
    prompt += f"Hanya menggunakan informasi yang disediakan, tentukan penyakit yang relevan di antara daftar berikut:" + "\n"
    for d in disease_list:
        prompt += f"- {d}" + "\n"
    prompt += "\n"
    prompt += "Jawaban akhir berupa JSON dengan field adalah nama dari penyakit, dan value-nya adalah 0 atau 1: 0 berarti tidak relevan dan 1 berarti relevan." + "\n"
    prompt += "Sebagai contoh, jika semuanya relevan, maka jawabannya adalah sebagai berikut:" + "\n"
    prompt += "{" + ", ".join([f"\"{d}\": 1" for d in disease_list]) + "}"

    result = llm.invoke(prompt).strip()
    return result

if __name__ == "__main__":
    llm = LLM()
    complaint = "Dok, saya punya alergi debu dan sering pilek berhari-hari yang bikin hidung tersumbat, kadang sampai penciuman berkurang. Apakah alergi bisa memicu sinusitis dan bagaimana pencegahannya?"
    result = ask_symptom_occurence(llm, complaint, "BAB tidak lancar")
    print(result)
