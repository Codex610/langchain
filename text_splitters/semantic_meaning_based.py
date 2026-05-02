from langchain_text_splitters import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

text_splitter = SemanticChunker(
    embedding,
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1
)

sample = """Technology is rapidly transforming how people live and work in modern society. Artificial intelligence is helping automate tasks that once required human effort. Many industries are adopting data-driven decision-making to improve efficiency and accuracy. At the same time, education systems are evolving to include digital learning platforms. Students now have access to global knowledge from anywhere in the world.

Nature, however, continues to remind us of the importance of balance and sustainability. Climate change is affecting ecosystems and human life across the planet. Protecting the environment has become a shared responsibility for all nations. Alongside this, mental health awareness is growing as people recognize the need for emotional well-being. A healthy mind and a healthy planet are both essential for a better future."""

docs = text_splitter.create_documents([sample])

print(len(docs))
print(docs)