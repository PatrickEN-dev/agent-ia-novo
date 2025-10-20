import os
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

WAY_DB = os.getenv("WAY_DB", "db")
embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
embeddings = OpenAIEmbeddings(model=embedding_model)

PROMPT_BASE = "Responda a pergunta do usuário usando SOMENTE o conteúdo abaixo. Se não souber, responda 'Não sei.'"

db = Chroma(persist_directory=WAY_DB, embedding_function=embeddings)
model = ChatOpenAI(model=os.getenv("CHAT_MODEL", "gpt-4o-mini"), temperature=0)


def question_answering():
    question = input("Digite sua pergunta: ")
    try:
        docs = db.similarity_search(question, k=3)
    except Exception as e:
        print("Erro na busca vetorial:", e)
        return
    if not docs:
        print("Não sei.")
        return
    kbase = "\n\n----\n\n".join(d.page_content for d in docs)
    prompt = (
        f"{PROMPT_BASE}\n\n[CONTEUDO]\n{kbase}\n\n[PERGUNTA]\n{question}\n\n[RESPOSTA]"
    )
    try:
        resposta = model.invoke(prompt).content
    except Exception as e:
        print("Erro ao gerar resposta:", e)
        return
    print(resposta)


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY não encontrada. Defina no .env.")
    else:
        question_answering()
