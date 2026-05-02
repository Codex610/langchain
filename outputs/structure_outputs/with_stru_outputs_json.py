from langchain_ollama import ChatOllama
from typing import TypedDict,Annotated,Optional,Literal
from pydantic import BaseModel,Field

model = ChatOllama(
    model="mistral", 
    temperature=0.7
)

## schema
json_schema = {
    "title":"Review",
    "type":"object",
    "properties":{
        "key_themes":{
            "type":"array",
            "items":{
                "type":"string"
            },
            "description":"Write down all the key themes discussed in the review in a list"
        },
        "summary":{
            "type":"string",
            "description":"A Brief summary of the review"
        },
        "sentiment":{
            "type":"string",
            "enum":["pos","neg"],
            "description":"Return sentiment of the review either negative,positive or neutral"
        },
        "pros":{
            "type":["array","null"],
            "items":{
                "type":"string"
            },
            "description":"Write down all the pros inside a list"
        },
        "cons":{
            "type":["array","null"],
            "items":{
                "type":"string"
            },
            "description":"Write down all the cons inside a list"
        },
        "name":{
            "type":["string","null"],
            "description":"Write the name of the reviewer"
        },
        "required":["key_themes","summary","sentiment"]
    }
}

structured_model = model.with_structured_output(json_schema)

result = structured_model.invoke("""A Machine Learning Engineer plays a crucial role in designing, building, and deploying scalable machine learning models that drive real-world applications such as recommendation systems, fraud detection, and predictive analytics. This role requires a strong foundation in programming (commonly using Python), data structures, and algorithms, along with practical knowledge of machine learning frameworks and tools. Beyond just building models, ML Engineers focus on optimizing performance, handling large-scale data pipelines, and ensuring models work efficiently in production environments. They often collaborate with data scientists and software engineers to bridge the gap between research and implementation. Overall, it is a highly in-demand and rewarding career path, offering excellent growth opportunities, competitive salaries, and the chance to work on cutting-edge technologies shaping the future. Review by Rajneesh chauhan.""")

print(result.name)