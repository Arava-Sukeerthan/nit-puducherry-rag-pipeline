from optimization.reward_model import (
    evaluate_response
)

from optimization.response_refiner import (
    refine_response
)

def optimize_response(
    query,
    answer
):

    print("\nOPTIMIZER STARTED")

    score = evaluate_response(
        query,
        answer
    )

    print(
        f"\nRECEIVED SCORE: {score}"
    )

    if score >= 8:

        print(
            "\nRESPONSE ACCEPTED"
        )

        return answer

    print(
        "\nREFINEMENT TRIGGERED"
    )

    improved = refine_response(
        query,
        answer
    )

    print(
        "\nREFINEMENT COMPLETE"
    )

    return improved