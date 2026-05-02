from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline

# llm = HuggingFacePipeline.from_model_id(
#     model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
#     task = 'text-generation',
#     model_kwargs={"device_map": "auto"},
#     pipeline_kwargs=dict(
#         temperature=0.5,
#         max_new_tokens = 100
#     )
# )

# model = ChatHuggingFace(llm=llm)

# prompt = PromptTemplate(
#     template='Write a summary for the following poem - \n {poem}',
#     input_variables=['poem']
# )

# parser = StrOutputParser()

loader = PyPDFLoader('document_loader\sample_report.pdf')

docs = loader.load()

# print(docs)
# print(type(docs))
print(len(docs))
print(docs[0].page_content)
print(docs[1].metadata)
# print(type(docs[0]))

# chain = prompt | model | parser

# result = chain.invoke({'poem':docs[0].page_content})

# print(result)