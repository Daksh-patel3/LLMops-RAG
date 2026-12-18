from deepeval.dataset.dataset import EvaluationDataset
from deepeval.test_case.llm_test_case import LLMTestCase
from dotenv import load_dotenv
from pathlib import Path
from rag_workflow import graph

load_dotenv()

#create paths
ROOT=Path(__file__).parent
GOLDEN_PATH=ROOT/"datasets"/"goldens"/"golden_dataset.json"
EVALUATION_DATA_DIR=GOLDEN_PATH.parent.parent/"eval_dataset"

#create dir
EVALUATION_DATA_DIR.mkdir(parents=True, exist_ok=True)

#Evaulation dataset
dataset=EvaluationDataset()
dataset.add_goldens_from_json_file(
    file_path=GOLDEN_PATH.as_posix()
)

# separate dataset that holds only the test cases, so the saved file
# doesn't also contain the goldens (whose actual_output is always null)
eval_dataset=EvaluationDataset()

for golden in dataset.goldens:
    final_state=graph.invoke({"query":golden.input})
    test_case=LLMTestCase(
        input=golden.input,
        actual_output=final_state.get("response"),
        expected_output=golden.expected_output,
        retrieval_context=[doc.page_content for doc in final_state.get("retrieved_docs")]
    )
    eval_dataset.add_test_case(test_case=test_case)

eval_dataset.save_as(file_type='json', directory=EVALUATION_DATA_DIR.as_posix(),
                file_name="evaluation_dataset",
                include_test_cases=True)
