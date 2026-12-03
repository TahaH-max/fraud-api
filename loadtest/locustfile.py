

import random

from locust import HttpUser, between, task


def random_tx():
    return {
        "time": random.uniform(0, 172_800),
        "amount": round(random.expovariate(1 / 80), 2),
        "v": [random.gauss(0, 1) for _ in range(28)],
    }


class Scorer(HttpUser):
    wait_time = between(0.01, 0.1)

    @task(9)
    def score_one(self):
        self.client.post("/v1/score", json=random_tx())

    @task(1)
    def score_batch(self):
        self.client.post("/v1/score/batch", json={"transactions": [random_tx() for _ in range(50)]})
