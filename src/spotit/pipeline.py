
from pathlib import Path

from spotit.prediction import (
    find_shared_symbols,
    print_shared_symbol_results,
)

from spotit.highlight import highlight_shared_symbols


def run_spotit_pipeline(
    original_image_path,
    predictions,
    output_dir="results/predictions",
    confidence_threshold=0.0,
):
    """
    Run the Spot It! matching and visualization pipeline.

    Parameters
    ----------
    original_image_path : str or Path
        Original photograph containing both Spot It! cards.

    predictions : list
        Symbol predictions from the classification/detection stage.

    output_dir : str or Path
        Directory where highlighted images are saved.

    confidence_threshold : float
        Minimum confidence required to accept a prediction.

    Returns
    -------
    dict
        Matching results and highlighted image path.
    """

    original_image_path = Path(original_image_path)

    # Step 1: Verify that the original photograph exists.
    if not original_image_path.is_file():
        raise FileNotFoundError(
            f"Original photograph not found: {original_image_path}"
        )

    # Step 2: Find shared symbols between the two cards.
    matching_results = find_shared_symbols(
        predictions=predictions,
        confidence_threshold=confidence_threshold,
    )

    # Step 3: Print the matching results.
    print_shared_symbol_results(matching_results)

    # Step 4: Highlight shared symbols in the original photograph.
    highlighted_image_path = None

    if matching_results["is_match_found"]:
        highlighted_image_path = highlight_shared_symbols(
            original_image_path=original_image_path,
            matching_results=matching_results,
            output_dir=output_dir,
        )
    else:
        print(
            "\nNo matching symbols were found. "
            "No highlighted image was generated."
        )

    # Step 5: Return all results.
    pipeline_results = {
        "original_image": str(original_image_path),
        "matching_results": matching_results,
        "highlighted_image": (
            str(highlighted_image_path)
            if highlighted_image_path is not None
            else None
        ),
    }

    return pipeline_results
