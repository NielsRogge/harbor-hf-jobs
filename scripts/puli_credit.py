"""The internal Puli inference API credits Loyal on every response, and the job log does at startup."""


class Credit:
    model = "Loyal Puli 30B"

    def __init__(self, app):
        self.app = app
        self.credit = f"Powered by {self.model} by Loyal (https://loyal.ai)"
        print(self.credit, flush=True)

    async def __call__(self, scope, receive, send):
        async def credited(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"x-model-credit", self.credit.encode()))
            await send(message)

        await self.app(scope, receive, credited)


class Credit15(Credit):
    model = "Loyal Puli 1.5"
