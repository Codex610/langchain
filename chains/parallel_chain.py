from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

llm1 = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task = 'text-generation',
    model_kwargs={"device_map": "auto"},
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens = 100
    )
)

llm2 = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    model_kwargs={"device_map": "auto"},
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100
    )
)

model1 = ChatHuggingFace(llm=llm1)

model2 = ChatHuggingFace(llm=llm2)

prompt1 = PromptTemplate(
    template='Generate short and simple notes from the following text \n {text}',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template='Generate 5 short question answers from the following text \n {text}',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template='Merge the provided notes and quiz into a single document \n notes -> {notes} and {quiz}',
    input_variables=['notes','quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model1 | parser,
    'quiz': prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain

text = """
Machine learning is a core area of Artificial Intelligence that focuses on building systems capable of learning patterns from data and improving their performance over time without being explicitly programmed for every task. At its foundation, machine learning relies on algorithms that can identify relationships within structured or unstructured data, enabling applications such as prediction, classification, recommendation, and anomaly detection. There are several primary paradigms: supervised learning, where models are trained on labeled data to predict outcomes; unsupervised learning, which uncovers hidden structures or groupings in unlabeled data; and reinforcement learning, where agents learn optimal actions through interaction with an environment using rewards and penalties. Modern machine learning often involves techniques like Neural Networks and deep learning, which mimic aspects of the human brain to process complex inputs such as images, speech, and text. The typical workflow includes data collection, preprocessing, feature engineering, model selection, training, evaluation, and deployment. Widely used tools and frameworks such as TensorFlow and PyTorch have made it easier for developers and researchers to build scalable and efficient models. Today, machine learning powers many real-world systems, including search engines, fraud detection systems, recommendation engines, self-driving vehicles, and natural language processing applications like chatbots, making it one of the most transformative technologies of the modern era.
"""
result = chain.invoke({'text':text})

print(result)

chain.get_graph().print_ascii()