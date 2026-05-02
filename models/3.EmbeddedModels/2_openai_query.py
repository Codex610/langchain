from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large',dimensions=32)

documents = [
    "Delhi is the capital of india",
    "My name is Rajneesh chauhan",
    "I belongs to Lucknow"
]

result = embedding.embed_documents(documents)

print(str(result))