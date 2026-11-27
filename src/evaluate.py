"""
Ragas Evaluation for Travel Chatbot
RUBRIC: Evaluation Framework (RAGAS) (8 marks total)
- RAGAS evaluation implemented (3 marks)
- Golden dataset created (2 marks)
- All four metrics computed (2 marks)
- Results saved with pass/fail logic (1 mark)

TASK: Implement Ragas evaluation with 4 metrics
"""
import os
import json
import logging
import asyncio
import pandas as pd
from pathlib import Path
from typing import List, Dict

# aevaluate (async) is used because run_ragas_evaluation() already runs inside an event loop.
# Calling the sync evaluate() there makes Ragas nest event loops (nest_asyncio), which hangs on Python 3.14.
from ragas import aevaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
from datasets import Dataset

from src.search_engine import TravelSearchEngine
from src.config import Config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("evaluation")

METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


class TravelChatbotEvaluator:
    """Evaluates Travel Chatbot using Ragas metrics"""

    def __init__(self):
        # Initialize search engine and golden dataset path
        self.engine = TravelSearchEngine()
        self.golden_dataset_path = Path("data") / "golden_dataset.json"

    def load_golden_dataset(self) -> List[Dict]:
        """
        Load golden dataset for evaluation

        Check if file exists, if not create sample dataset
        """
        if not self.golden_dataset_path.exists():
            logger.warning(f"Golden dataset not found at {self.golden_dataset_path}")
            logger.info("Creating sample golden dataset...")
            return self._create_sample_dataset()

        with open(self.golden_dataset_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _create_sample_dataset(self) -> List[Dict]:
        """
        Create sample golden dataset if not exists

        List of dicts with 'question' and 'ground_truth' keys,
        saved to golden_dataset_path
        """
        sample_data = [
            {
                "question": "What are the baggage allowance rules for international flights?",
                "ground_truth": "Checked and cabin baggage allowances on international flights depend on the "
                                "route, cabin class and fare type booked. The allowance is shown on the ticket, "
                                "and baggage above the allowance is charged as excess baggage under the "
                                "airline's conditions of carriage."
            },
            {
                "question": "What is Air India's cancellation policy?",
                "ground_truth": "Air India cancellation charges depend on the fare type and how close to "
                                "departure the booking is cancelled; the applicable fee is deducted and the "
                                "balance refunded per the fare rules. If Air India cancels or significantly "
                                "changes the flight, the passenger can choose an alternative flight or a refund."
            },
            {
                "question": "Do I need a visa to travel from India to UK?",
                "ground_truth": "Yes. Indian passport holders need a UK visa, such as a Standard Visitor visa, "
                                "to travel to the United Kingdom, and should apply before travel."
            },
            {
                "question": "What are the refund policies for flight cancellations?",
                "ground_truth": "If the airline cancels or significantly changes a flight and the passenger "
                                "chooses not to travel or accept an alternative, the passenger is entitled to a "
                                "refund of the fare and unused ancillary fees to the original form of payment, "
                                "even on a non-refundable ticket."
            },
            {
                "question": "What documents do I need for international travel?",
                "ground_truth": "International travellers need a valid passport (often valid for at least six "
                                "months beyond travel), any required visa for the destination and transit "
                                "countries, their ticket or booking confirmation, and any health or entry "
                                "documents the destination requires."
            }
        ]

        # Save sample dataset
        self.golden_dataset_path.parent.mkdir(exist_ok=True)
        with open(self.golden_dataset_path, 'w', encoding='utf-8') as f:
            json.dump(sample_data, f, indent=2)

        logger.info(f"Sample golden dataset saved to {self.golden_dataset_path}")
        return sample_data

    def generate_responses(self, questions: List[str]) -> tuple:
        """
        Generate responses for questions

        For each question:
        1. Search for documents
        2. Synthesize response
        3. Collect contexts
        Return (answers, contexts)
        """
        answers = []
        contexts = []

        for question in questions:
            logger.info(f"Generating answer for: {question}")

            try:
                # Search for relevant documents
                docs, _ = self.engine.search_by_text(question, k=5)

                # Generate answer
                answer = self.engine.synthesize_response(docs, question)

                # Collect contexts (retrieved documents)
                context_texts = [doc.page_content for doc in docs]

                answers.append(answer)
                contexts.append(context_texts)

            except Exception as e:
                logger.error(f"Error generating answer for '{question}': {e}")
                answers.append("Error generating answer.")
                contexts.append([])

        return answers, contexts

    def _get_ragas_models(self):
        """
        Reuse the search engine's Azure OpenAI LLM and embeddings for Ragas,
        so Ragas doesn't look for a separate OPENAI_API_KEY.
        """
        # gpt-5-mini is a reasoning model: it only accepts the default temperature
        # and may reject the "n" parameter, so tell Ragas not to change either
        try:
            ragas_llm = LangchainLLMWrapper(self.engine.llm, bypass_temperature=True, bypass_n=True)
        except TypeError:
            ragas_llm = LangchainLLMWrapper(self.engine.llm)

        return ragas_llm, LangchainEmbeddingsWrapper(self.engine.embeddings)

    def _extract_scores(self, results) -> Dict[str, float]:
        """
        Convert the Ragas result object into one average score per metric.
        (Newer Ragas versions return per-question scores, so we average them.)
        """
        try:
            df = results.to_pandas()
            return {m: float(df[m].mean()) for m in METRIC_NAMES if m in df.columns}
        except AttributeError:
            return {m: float(results[m]) for m in METRIC_NAMES}

    async def run_ragas_evaluation(self):
        """
        Run Ragas evaluation

        1. Load golden dataset
        2. Generate responses
        3. Prepare dataset dict
        4. Run Ragas evaluation with 4 metrics
        5. Save results
        """
        logger.info("=" * 70)
        logger.info("Starting Ragas Evaluation...")
        logger.info("=" * 70)

        # Load golden dataset
        golden_data = self.load_golden_dataset()

        if not golden_data:
            logger.error("No evaluation data available")
            return None

        logger.info(f"Loaded {len(golden_data)} test cases")

        # Extract questions and ground truths
        # (ground_truth is a single string per question for the "ground_truth" column)
        questions = [item["question"] for item in golden_data]
        ground_truths = [item["ground_truth"] for item in golden_data]

        # Generate answers and contexts
        logger.info("\nGenerating responses...")
        answers, contexts = self.generate_responses(questions)

        # Prepare dataset for Ragas
        dataset_dict = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths
        }

        # Create HuggingFace Dataset
        hf_dataset = Dataset.from_dict(dataset_dict)

        logger.info("\nRunning Ragas metrics...")
        logger.info("Metrics: faithfulness, answer_relevancy, context_precision, context_recall")

        # Run evaluation
        try:
            ragas_llm, ragas_embeddings = self._get_ragas_models()

            results = await aevaluate(
                hf_dataset,
                metrics=[
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall
                ],
                llm=ragas_llm,
                embeddings=ragas_embeddings,
                # gpt-5-mini is a reasoning model and can be slow: allow longer per call,
                # and run fewer calls in parallel to avoid Azure rate limits
                run_config=RunConfig(timeout=600, max_workers=4, max_retries=10, max_wait=90),
            )

            # Warn if any metric failed to score some questions (blank in the CSV)
            try:
                failed = results.to_pandas()[METRIC_NAMES].isna().sum()
                for metric, count in failed.items():
                    if count:
                        logger.warning(f"{metric}: {count} question(s) could not be scored")
            except Exception:
                pass

            scores = self._extract_scores(results)

            logger.info("\n" + "=" * 70)
            logger.info("EVALUATION RESULTS")
            logger.info("=" * 70)
            logger.info(f"\nRagas Scores:")
            logger.info(f"  Faithfulness:       {scores['faithfulness']:.4f}")
            logger.info(f"  Answer Relevancy:   {scores['answer_relevancy']:.4f}")
            logger.info(f"  Context Precision:  {scores['context_precision']:.4f}")
            logger.info(f"  Context Recall:     {scores['context_recall']:.4f}")
            logger.info("=" * 70)

            # Per-question scores (one row per test case), for the detailed CSV
            try:
                per_question = results.to_pandas()
            except AttributeError:
                per_question = None

            # Save detailed results
            self._save_results(scores, dataset_dict, per_question)

            return scores

        except Exception as e:
            logger.error(f"Ragas evaluation failed: {e}")
            logger.error("Check your Azure OpenAI settings in .env (endpoint, key, deployments)")
            return None

    def _save_results(self, results: dict, dataset_dict: dict, per_question=None):
        """
        Save evaluation results to file

        Save summary JSON and detailed CSV
        """
        output_dir = Path("reports")
        output_dir.mkdir(exist_ok=True)

        # Save summary
        summary = {
            "faithfulness": float(results.get('faithfulness', 0)),
            "answer_relevancy": float(results.get('answer_relevancy', 0)),
            "context_precision": float(results.get('context_precision', 0)),
            "context_recall": float(results.get('context_recall', 0)),
            "total_test_cases": len(dataset_dict["question"])
        }

        summary_path = output_dir / "evaluation_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"\n✅ Evaluation summary saved to {summary_path}")

        # Save detailed results
        detailed_df = pd.DataFrame(dataset_dict)

        # Add each question's four metric scores so weak questions are easy to spot
        if per_question is not None:
            for metric in METRIC_NAMES:
                if metric in per_question.columns:
                    detailed_df[metric] = per_question[metric].round(4).values
        detailed_path = output_dir / "evaluation_detailed.csv"
        detailed_df.to_csv(detailed_path, index=False)

        logger.info(f"✅ Detailed results saved to {detailed_path}")

    def run(self):
        """Run evaluation (sync wrapper)"""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(self.run_ragas_evaluation())


def run_evaluation():
    """
    Main evaluation function

    Run evaluator and check if results pass thresholds
    """
    evaluator = TravelChatbotEvaluator()
    results = evaluator.run()

    if results:
        # Check if evaluation passes minimum thresholds
        min_faithfulness = 0.7
        min_relevancy = 0.7

        passed = (
            results.get('faithfulness', 0) >= min_faithfulness and
            results.get('answer_relevancy', 0) >= min_relevancy
        )

        if passed:
            logger.info("\n✅ EVALUATION PASSED")
            return 0
        else:
            logger.warning("\n⚠️  EVALUATION BELOW THRESHOLDS")
            return 1
    else:
        logger.error("\n❌ EVALUATION FAILED")
        return 1


if __name__ == "__main__":
    import sys
    exit_code = run_evaluation()
    sys.exit(exit_code)
