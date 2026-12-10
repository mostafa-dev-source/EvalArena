
from pathlib import Path
from threading import Lock

from evalarena.llm.pretrained_model import (
    PretrainedLanguageModel,
)

from evalarena.llm.text_generator import (
    TextGenerator,
)

from evalarena.api.schemas.llm import (
    GenerationRequest,
    GenerationResponse,
)


class ModelUnavailableError(RuntimeError):
    pass


class LLMService:

    def __init__(
        self,
        model_path="checkpoints/evalarena-gpt2",
        device="cpu",
    ):

        self.model_path = Path(model_path)
        self.device = device

        self.model = None
        self.generator = None

        # Protect model loading and generation.
        self.lock = Lock()

    def _load_model(self):

        if self.generator is not None:
            return

        if not self.model_path.is_dir():
            raise ModelUnavailableError(
                "Local model checkpoint is unavailable."
            )

        try:
            # Reuse our existing model loader.
            model = PretrainedLanguageModel(
                model_name=str(
                    self.model_path.resolve()
                ),
                device=self.device,
            )

            model.load()

            # Reuse our existing text generator.
            generator = TextGenerator(model)

        except (OSError, ValueError, RuntimeError) as error:

            raise ModelUnavailableError(
                "Unable to load EvalArena model."
            ) from error

        self.model = model
        self.generator = generator

    def get_info(self):

        with self.lock:

            self._load_model()

            info = self.model.get_model_info()

            # Avoid exposing local filesystem paths.
            info["model_name"] = "EvalArena-GPT2"

            return info

    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:

        with self.lock:

            self._load_model()

            result = self.generator.generate(
                **request.model_dump()
            )

            return GenerationResponse(
                model_name="EvalArena-GPT2",
                **result,
            )
