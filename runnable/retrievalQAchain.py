from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA

## Initialize the llm
llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task = 'text-generation',
    model_kwargs={"device_map": "auto"},
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens = 100
    )
)

model = ChatHuggingFace(llm=llm)

## create a prompt template
prompt = PromptTemplate(
    input_variables=['topic'],
    template='Suggest a catchy blog title about {topic}'
)

## Create a LLMChain
chain = LLMChain(llm=model,prompt=prompt)

## Define the input
topic = input("Enter a topic: ")
output = chain.run(topic)

## Print the output
print("Generated blog title:",output)