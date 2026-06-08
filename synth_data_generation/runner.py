from langchain.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from role import Pipeline
import time


class Runner:
    def __init__(self, pipeline: Pipeline, llm, no_format_instructions: bool = False):
        if no_format_instructions:
            self.prompt = ChatPromptTemplate.from_template(pipeline.input_template)
        else:
            self.prompt = ChatPromptTemplate.from_template(
                pipeline.input_template
            ).partial(
                format_instructions=pipeline.output_parser.get_format_instructions()
            )
        self.chain = self.prompt | llm | pipeline.output_parser

    def invoke(self, input: dict = {}, max_trials: int = 3):
        trials = 0
        while trials < max_trials:
            trials += 1
            try:
                return self.chain.invoke(input)
            except Exception as e:
                print(f"Error: {e}")
                time.sleep(1)
                continue
        raise Exception("Failed to invoke the pipeline")

    def batch(self, inputs, max_trials: int = 3):
        trails = 0
        while trails < max_trials:
            trails += 1
            try:
                return self.chain.batch(inputs)
            except Exception as e:
                print(f"Error: {e}")
                time.sleep(1)
                continue
        raise Exception("Failed to invoke the pipeline")
