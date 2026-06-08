from langchain.output_parsers import PydanticOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field
from . import Pipeline
from typing import Optional


class QueryGeneratorOutput(BaseModel):
    thought: Optional[str] = Field(description="Thought on generating the query")
    user_query: str = Field(description="Generated user query")
    topic: Optional[str] = Field(description="Topic of the query")


class QueryGeneratorSimpleOutput(BaseModel):
    thought: Optional[str] = Field(description="Thought on generating the query")
    query: str = Field(description="Generated user query")
    topic: Optional[str] = Field(description="Topic of the query")


query_generator_output_parser = PydanticOutputParser(
    pydantic_object=QueryGeneratorOutput
)
query_generator_simple_output_parser = PydanticOutputParser(
    pydantic_object=QueryGeneratorSimpleOutput
)


query_generator = Pipeline(
    input_template="""You are a query generator who generates queries based on web documents. In this task, you are given a pair of documents. Your first mission is to generate a query that is relevant to the first document (Document A) but IRRELEVANT to the second document (Document B). Your generated query should be {query_length}, {clarity}, and in {language}. After generating the query, you are asked to write down a short, keyword-based topic of the query ALWAYS IN ENGLISH, like: "medicine and healthcare", "computer programming", "food", "cars and automobiles", "education".

Here are the documents:

Document A (Your query should be RELEVANT to this document):

<doc>
{doc_a}
</doc>

Document B (Your query should be IRRELEVANT to this document):

<doc>
{doc_b}
</doc>

Your output must always be a JSON object only, first writing down your thought, then the query, and finally the topic. Do not output anything else. If you think you can't generate a query, you can leave the query and topic empty. Be creative!

{format_instructions}
""",
    output_parser=query_generator_output_parser,
)

# simple version without format instructions
query_generator_simple = Pipeline(
    input_template="""You are a query generator who generates queries based on web documents. In this task, you are given a pair of documents. Your first mission is to generate a query that is relevant to the first document (Document A) but IRRELEVANT to the second document (Document B). Your generated query should be {query_length}, {clarity}, and in {language}. After generating the query, you are asked to write down a short, keyword-based topic of the query ALWAYS IN ENGLISH, like: "medicine and healthcare", "computer programming", "food", "cars and automobiles", "education".

Here are the documents:

Document A (Your query should be RELEVANT to this document):

<doc>
{doc_a}
</doc>

Document B (Your query should be IRRELEVANT to this document):

<doc>
{doc_b}
</doc>

Your output must always be a JSON object only, first writing down your thought, then the query, and finally the topic. Do not output anything else. If you think you can't generate a query, you can leave the query and topic empty. Be creative!""",
    output_parser=query_generator_simple_output_parser,
)


# even simpler prompt
query_generator_simple_no_query_constraints = Pipeline(
    input_template="""You are a query generator who generates queries based on web documents. In this task, you are given a pair of documents. Your first mission is to generate a query that is relevant to the first document (Document A) but IRRELEVANT to the second document (Document B). Your generated query should be in English. After generating the query, you are asked to write down a short, keyword-based topic of the query ALWAYS IN ENGLISH, like: "medicine and healthcare", "computer programming", "food", "cars and automobiles", "education".

Here are the documents:

Document A (Your query should be RELEVANT to this document):

<doc>
{doc_a}
</doc>

Document B (Your query should be IRRELEVANT to this document):

<doc>
{doc_b}
</doc>

Your output must always be a JSON object only, first writing down your thought, then the query, and finally the topic. Do not output anything else. If you think you can't generate a query, you can leave the query and topic empty. Be creative!""",
    output_parser=query_generator_simple_output_parser,
)


# even simpler prompt
query_generator_simple_no_query_constraints_just_positive = Pipeline(
    input_template="""You are a search query generator. Given a web document, generate a specific search query that someone would use to find information available within this document. The query should be natural and match how real users search - write it as if someone typed it into a search engine, and always in English.

Document:
{doc}

Your output must be a JSON object with a single field:
- "query": the search query that would lead to this document's information""",
    output_parser=query_generator_simple_output_parser,
)
