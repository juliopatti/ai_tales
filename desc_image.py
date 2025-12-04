from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from prompts.tales.module import (
    FIGURAS_SYSTEM_PROMPT,
    FIGURAS_HUMAN_PROMPT,
    figuras_parser,
    IMAGEM_PRINCIPAL_SYSTEM_PROMPT,
    IMAGEM_PRINCIPAL_HUMAN_PROMPT,
    imagem_principal_parser,
)

def build_figuras_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=FIGURAS_SYSTEM_PROMPT),
            ("human", FIGURAS_HUMAN_PROMPT),
        ]
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",   # você já está usando esse
        response_mime_type="application/json",
    )

    return prompt | model | figuras_parser

chain_fig = build_figuras_chain()


def build_imagem_principal_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=IMAGEM_PRINCIPAL_SYSTEM_PROMPT),
            ("human", IMAGEM_PRINCIPAL_HUMAN_PROMPT),
        ]
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        response_mime_type="application/json",
    )

    return prompt | model | imagem_principal_parser

chain_img = build_imagem_principal_chain()
