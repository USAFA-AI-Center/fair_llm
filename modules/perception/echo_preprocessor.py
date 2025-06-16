from fair_llm.core.interfaces.perception import AbstractPerception

class EchoPreprocessor(AbstractPerception):
    def process_input(self, raw_input, **kwargs):
        return raw_input

    async def aprocess_input(self, raw_input, **kwargs):
        return self.process_input(raw_input)