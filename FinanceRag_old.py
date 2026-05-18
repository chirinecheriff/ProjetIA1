import os
import json
from pathlib import Path
import streamlit as st

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ── Page setup ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Assistant Finance & Crypto", page_icon="📈", layout="centered")

# ── Config ──────────────────────────────────────────────────────────────────
DATA_DIR        = Path("data")
CHROMA_DIR      = Path("vectorstore")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL      = "llama-3.3-70b-versatile"
CHUNK_SIZE      = 800
CHUNK_OVERLAP   = 150
TOP_K           = 3



# RAG — Chargement des documents + ChromaDB


def load_pdf_documents(data_dir: Path):
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)

    pdf_paths = sorted(data_dir.glob("*.pdf"))
    txt_paths = sorted(data_dir.glob("*.txt"))
    all_paths = pdf_paths + txt_paths

    if not all_paths:
        return []

    documents = []

    for pdf_path in pdf_paths:
        try:
            loader = PyPDFLoader(str(pdf_path))
            pages = loader.load()
            for page in pages:
                page.metadata["source"] = pdf_path.name
            documents.extend(pages)
        except Exception as e:
            st.warning(f"Erreur PDF {pdf_path.name}: {e}")

    for txt_path in txt_paths:
        try:
            loader = TextLoader(str(txt_path), encoding="utf-8")
            pages = loader.load()
            for page in pages:
                page.metadata["source"] = txt_path.name
            documents.extend(pages)
        except Exception as e:
            st.warning(f"Erreur TXT {txt_path.name}: {e}")

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def create_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        return Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
    return Chroma.from_documents(chunks, embeddings, persist_directory=str(CHROMA_DIR))


def format_context(docs):
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "source_inconnue")
        page = doc.metadata.get("page", "?")
        if isinstance(page, int):
            page = page + 1
        parts.append(f"[Extrait {i} | source={source} | page={page}]\n{doc.page_content}")
    return "\n\n".join(parts)


def format_sources(docs):
    unique_sources = []
    for doc in docs:
        source = doc.metadata.get("source", "source_inconnue")
        page = doc.metadata.get("page", "?")
        if isinstance(page, int):
            page = page + 1
        item = f"{source} (page {page})"
        if item not in unique_sources:
            unique_sources.append(item)
    return ", ".join(unique_sources)



# OUTILS AGENT 


@tool
def rechercher_dans_documents(question: str) -> str:
    """Recherche des informations sur la finance, la crypto ou la blockchain dans les documents indexés.
    Utilise cet outil pour toute question sur Bitcoin, Ethereum, investissement, DeFi, marchés boursiers."""
    retriever = st.session_state.get("retriever")
    if not retriever:
        return "Erreur : la base de documents n'est pas chargée."
    docs = retriever.invoke(question)
    if not docs:
        return "Aucune information trouvée dans les documents pour cette question."
    context = format_context(docs)
    sources = format_sources(docs)
    return f"{context}\n\nSources : {sources}"


@tool
def calculer_rendement(capital_initial: float, taux_annuel: float, duree_annees: int) -> str:
    """Calcule le rendement d'un investissement avec intérêts composés.
    Paramètres : capital_initial (€), taux_annuel (%), duree_annees (années).
    Exemple : capital=1000, taux=5, duree=3."""
    try:
        taux = taux_annuel / 100
        capital_final = capital_initial * (1 + taux) ** duree_annees
        gain = capital_final - capital_initial
        return (
            f"Investissement initial : {capital_initial:.2f} €\n"
            f"Taux annuel : {taux_annuel:.2f} %\n"
            f"Durée : {duree_annees} ans\n"
            f"Capital final : {capital_final:.2f} €\n"
            f"Gain total : {gain:.2f} €"
        )
    except Exception as e:
        return f"Erreur de calcul : {e}"


@tool
def calculer_moyenne_portefeuille(actifs_json: str) -> str:
    """Calcule la performance moyenne d'un portefeuille à partir d'une liste JSON de rendements en %.
    Exemple : '[5.2, -3.1, 12.4, 8.0]'"""
    try:
        actifs = json.loads(actifs_json)
        if not isinstance(actifs, list) or not actifs:
            return "Erreur : fournissez une liste JSON non vide. Exemple : [5.2, -3.1, 12.4]"
        actifs = [float(a) for a in actifs]
        moyenne = sum(actifs) / len(actifs)
        minimum = min(actifs)
        maximum = max(actifs)
        return (
            f"Performance moyenne : {moyenne:.2f} %\n"
            f"Meilleure performance : {maximum:.2f} %\n"
            f"Moins bonne performance : {minimum:.2f} %"
        )
    except Exception as e:
        return f"Erreur : {e}"


@tool
def generer_strategie_investissement(profil: str) -> str:
    """Génère une stratégie d'investissement simple selon le profil de risque.
    Profils acceptés : 'prudent', 'modéré', 'agressif'."""
    profil = profil.strip().lower()
    strategies = {
        "prudent": (
            "Stratégie Prudente :\n"
            "1. 60% Obligations et bons du trésor\n"
            "2. 30% Actions de grandes entreprises stables (dividendes)\n"
            "3. 10% Or ou actifs refuges\n"
            "Objectif : préserver le capital avec un rendement modéré (2-4% /an)."
        ),
        "modéré": (
            "Stratégie Modérée :\n"
            "1. 40% Actions diversifiées (ETF S&P500, CAC40)\n"
            "2. 30% Obligations\n"
            "3. 20% Immobilier (REITs)\n"
            "4. 10% Crypto (Bitcoin, Ethereum uniquement)\n"
            "Objectif : croissance équilibrée (5-8% /an)."
        ),
        "agressif": (
            "Stratégie Agressive :\n"
            "1. 50% Actions growth (technologie, IA)\n"
            "2. 30% Cryptomonnaies (BTC, ETH, altcoins)\n"
            "3. 20% Investissements à haut risque (startups, DeFi)\n"
            "Objectif : maximiser les gains avec risque élevé (10%+ /an)."
        ),
    }
    if profil not in strategies:
        return "Profil non reconnu. Choisissez parmi : 'prudent', 'modéré', 'agressif'."
    return strategies[profil]


# ── Liste des outils
TOOLS = [
    rechercher_dans_documents,
    calculer_rendement,
    calculer_moyenne_portefeuille,
    generer_strategie_investissement,
]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}



# AGENT — Logique agentique 


def run_agent(question: str, llm: ChatGroq) -> tuple[str, str]:
    """
    Logique agentique :
    1. Le LLM reçoit la question
    2. Il décide quel outil utiliser
    3. Python exécute l'outil
    4. Le résultat revient au LLM
    5. Le LLM génère la réponse finale
    """
    llm_with_tools = llm.bind_tools(TOOLS)

    messages = [
        SystemMessage(content=(
            "Tu es un assistant expert en finance, cryptomonnaies et investissement. "
            "Tu as accès à plusieurs outils : "
            "- rechercher_dans_documents : pour toute question sur Bitcoin, Ethereum, blockchain, DeFi, marchés. "
            "- calculer_rendement : pour calculer un rendement avec intérêts composés. "
            "- calculer_moyenne_portefeuille : pour analyser les performances d'un portefeuille. "
            "- generer_strategie_investissement : pour créer une stratégie selon le profil (prudent/modéré/agressif). "
            "Utilise toujours l'outil le plus adapté à la question. "
            "Réponds en français, de manière claire et structurée."
        )),
        HumanMessage(content=question),
    ]

    # Première réponse du LLM
    first_response = llm_with_tools.invoke(messages)
    messages.append(first_response)

    tool_used = "Aucun outil"

    # Si l'agent décide d'utiliser un outil
    if first_response.tool_calls:
        for tool_call in first_response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_used = tool_name

            selected_tool = TOOLS_BY_NAME.get(tool_name)
            if not selected_tool:
                tool_output = f"Outil '{tool_name}' introuvable."
            else:
                tool_output = selected_tool.invoke(tool_args)

            messages.append(ToolMessage(
                content=tool_output,
                tool_call_id=tool_call["id"],
            ))

        # Réponse finale après exécution de l'outil
        final_response = llm_with_tools.invoke(messages)
        return final_response.content, tool_used

    return first_response.content, tool_used



# INITIALISATION RAG 


@st.cache_resource(show_spinner=False)
def init_rag():
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        return None, None, "La variable GROQ_API_KEY est absente du fichier .env."

    documents = load_pdf_documents(DATA_DIR)
    if not documents:
        return None, None, "Aucun fichier (.pdf ou .txt) trouvé dans le dossier 'data'."

    chunks = split_documents(documents)
    vectorstore = create_vectorstore(chunks)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = ChatGroq(model=GROQ_MODEL, temperature=0, api_key=groq_api_key)

    return retriever, llm, None



# INTERFACE STREAMLIT


def main():
    st.title("📈 Assistant Finance & Crypto")
    st.caption("Propulsé par LLaMA 3.3 · ChromaDB · Agent IA")

    # Chargement RAG
    with st.spinner("Chargement des documents et de l'agent..."):
        retriever, llm, error_msg = init_rag()

    if error_msg:
        st.error(error_msg)
        st.stop()

    # Stocker retriever dans session pour que les outils y accèdent
    st.session_state["retriever"] = retriever

    # Message de bienvenue
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Bonjour ! Je suis votre assistant Finance & Crypto intelligent.\n\n"
                    "Je peux :\n"
                    "- 🔍 **Rechercher** dans vos documents (Bitcoin, Ethereum, blockchain...)\n"
                    "- 💰 **Calculer** le rendement d'un investissement\n"
                    "- 📊 **Analyser** les performances d'un portefeuille\n"
                    "- 🎯 **Générer** une stratégie selon votre profil (prudent/modéré/agressif)"
                ),
                "tool_used": None,
            }
        ]

    # Afficher les messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tool_used") and msg["tool_used"] != "Aucun outil":
                st.caption(f"🔧 Outil utilisé : `{msg['tool_used']}`")

    # Input utilisateur
    if user_question := st.chat_input("Ex: Qu'est-ce que le Bitcoin halving ? / Calcule le rendement de 1000€ à 5% sur 3 ans"):
        st.session_state.messages.append({"role": "user", "content": user_question, "tool_used": None})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("L'agent réfléchit et choisit le bon outil..."):
                answer, tool_used = run_agent(user_question, llm)
                st.markdown(answer)
                if tool_used and tool_used != "Aucun outil":
                    st.caption(f"🔧 Outil utilisé : `{tool_used}`")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "tool_used": tool_used,
        })


if __name__ == "__main__":
    main()