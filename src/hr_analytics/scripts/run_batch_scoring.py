"""Run batch scoring task immediately."""

from hr_analytics.workers.tasks import batch_score_all_employees


if __name__ == "__main__":
    result = batch_score_all_employees()
    print(result)
