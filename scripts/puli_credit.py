"""The internal Puli inference API credits Loyal on every response."""


class Credit:
    def __init__(self, app):
        self.app = app
        print("Powered by Loyal Puli 30B by Loyal (https://loyal.ai)", flush=True)

    async def __call__(self, scope, receive, send):
        async def credited(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append(
                    (b"x-model-credit", b"Powered by Loyal Puli 30B by Loyal (https://loyal.ai)")
                )
            await send(message)

        await self.app(scope, receive, credited)
