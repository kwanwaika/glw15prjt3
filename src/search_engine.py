"""
Travel Search Engine with RAG
RUBRIC: Search Engine Implementation (13 marks total)
- TravelSearchEngine initialized correctly (4 marks)
- search_by_text performs similarity search (3 marks)
- synthesize_response generates grounded answers (4 marks)
- Governance checks integrated (2 marks)

TASK: Implement RAG search engine with governance integration
"""
import mlflow
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from src.config import Config
from governance.governance_gate import GovernanceGate
from src.vector_store import get_vector_store

class TravelSearchEngine:
    """RAG-powered search engine for travel queries"""

    def __init__(self):
        """
        Initialize search engine components

        1. Governance gate
        2. Azure Chat OpenAI (LLM)
        3. Azure OpenAI Embeddings
        4. Vector store using get_vector_store
        """
        # Initialize governance gate
        self.governance_gate = GovernanceGate()

        # Initialize Azure Chat OpenAI LLM
        self.llm = AzureChatOpenAI(
            api_key=Config.AZURE_OPENAI_API_KEY,
            azure_endpoint=Config.AZURE_OPENAI_ENDPOINT,
            api_version=Config.AZURE_OPENAI_API_VERSION,
            deployment_name=Config.AZURE_OPENAI_DEPLOYMENT_NAME,
            temperature=1  # gpt-5-mini only supports the default temperature (1)
        )

        # Initialize Azure OpenAI Embeddings
        self.embeddings = AzureOpenAIEmbeddings(
            api_key=Config.AZURE_OPENAI_API_KEY,
            azure_endpoint=Config.AZURE_OPENAI_ENDPOINT,
            azure_deployment=Config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            api_version=Config.AZURE_OPENAI_API_VERSION,
        )

        # Initialize Vector Store using get_vector_store function
        self.vector_store = get_vector_store(self.embeddings)

    def search_by_text(self, query_text: str, k: int = 5):
        """
        Search for travel information using a text query

        1. Set MLflow experiment
        2. Start MLflow run
        3. Validate input with governance gate
        4. Perform similarity search on vector store
        5. Log metrics to MLflow
        6. Return results and query
        """

        # Set MLflow experiment name from Config
        mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME)

        # nested=True lets this run sit inside another active run (e.g. ingestion)
        with mlflow.start_run(run_name="search_travel_info", nested=True):
            print(f"DEBUG: Text Query: {query_text}")

            # Validate input using governance gate
            gov_check = self.governance_gate.validate_input(query_text)

            if not gov_check['passed']:
                # Log governance failure event
                mlflow.set_tag("governance_status", "input_blocked")
                mlflow.log_dict({"violations": gov_check['violations']}, "governance_violations.json")
                return [], "Query blocked by security checks."

            # Log parameters to MLflow
            mlflow.log_param("k", k)
            mlflow.log_param("query_text", query_text)

            # Perform similarity search on vector store
            docs = self.vector_store.similarity_search(query_text, k=k)

            # Log metric for number of results
            mlflow.log_metric("results_count", len(docs))

            return docs, query_text

    def synthesize_response(self, docs, user_query):
        """
        Generate a conversational response based on retrieved documents

        1. Start MLflow run
        2. Build context from retrieved documents
        3. Create a prompt for the LLM
        4. Generate response using LLM
        5. Validate output with governance gate
        6. Log response to MLflow
        7. Return final response
        """

        mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME)

        with mlflow.start_run(run_name="synthesize_response", nested=True):
            # Handle case when no documents found
            if not docs:
                return ("I couldn't find any relevant information in our knowledge base. "
                        "Please try rephrasing your question or contact our support team.")

            # Build context from documents
            context = "\n".join([
                f"- {doc.page_content} (Source: {doc.metadata.get('source', 'Unknown')})"
                for doc in docs
            ])

            # Create prompt for LLM
            prompt = f"""
            You are a helpful travel assistant for WanderNest Travels, an online travel agency.
            Use the following information from our knowledge base to answer the customer's question.

            Knowledge Base Information:
            {context}

            Customer Question: "{user_query}"

            Instructions:
            - Answer ONLY using the Knowledge Base Information above. Do not add facts,
              rules or advice that are not stated there.
            - The answer may be split across several excerpts. Read all of them together
              and combine them. If they contain the answer, or part of it, give it - even
              if it is worded differently from the question.
            - Answer exactly what was asked, directly, in 1-3 sentences. Add another detail
              only if it is a condition or exception that changes the answer. Do not add a
              "supporting details" section or list related information that was not asked for.
            - Make the answer self-contained: start the first sentence by naming what the
              question asked about, using the question's key terms (for example, "The countries
              that require ... are ..." rather than just a list of countries).
            - Only if none of the excerpts relate to the question, say in one sentence that
              our knowledge base does not cover it and suggest contacting WanderNest support.
            - Do not include internal notes from the documents, such as "Recommended action"
              or "Confidence" ratings.
            - Do not end with offers of further help or follow-up questions.

            Example of the expected answer FORMAT (illustration only - do not use its content
            unless the same information appears in the Knowledge Base Information above):
            Question: "Has Emirates flight EK 507 from Mumbai to Dubai been cancelled?"
            Answer: "Yes - Emirates flight EK 507 from Mumbai to Dubai has been cancelled because
            of an A380 technical issue."
            """

            # Generate response using LLM
            response = self.llm.invoke(prompt).content

            # Validate output using governance gate
            gov_check = self.governance_gate.validate_output(response)

            if not gov_check['passed']:
                return "I generated a response but it didn't pass safety checks. Please rephrase your question."

            # Log response to MLflow as text file
            mlflow.log_text(response, "final_response.txt")

            return response
