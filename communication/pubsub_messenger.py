class PubSubMessenger:
    def __init__(self):
        self.messages = []

    def publish(self, sender: str, content: str):
        print(f"[{sender} published]: {content}")
        self.messages.append((sender, content))

    def get_all(self):
        return self.messages
