from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableBranch,RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser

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

## Define the input
topic = input("Enter a topic: ")

## Format the prompt manually using promptTemplate
formatted_prompt = prompt.format(topic=topic)

## Call the LLM directly
blog_title = model.predict(formatted_prompt)

## Print the output
print("Generated blog title:",blog_title)