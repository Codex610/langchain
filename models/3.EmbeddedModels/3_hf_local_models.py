from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Delhi is the capital of india",
    "My name is Rajneesh chauhan",
    "I belongs to Lucknow"
]

vector = embedding.embed_documents(documents)

print(str(vector))