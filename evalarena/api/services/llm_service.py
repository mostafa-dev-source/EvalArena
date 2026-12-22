
from pathlib import Path
from threading import Lock

from evalarena.api.schemas.llm import (
    GenerationRequest,
    GenerationResponse,
    ModelCatalogResponse,
    OllamaGenerationRequest,
    OllamaGenerationResponse,
)
from evalarena.llm.pretrained_model import (
    PretrainedLanguageModel,
)
from evalarena.llm.text_generator import (
    TextGenerator,
)
from evalarena.rag.generator import OllamaGenerator


class ModelUnavailableError(RuntimeError):
    pass


class LLMService:

    def __init__(
        self,
        model_path="checkpoints/evalarena-gpt2",
        device="cpu",
        ollama_generator=None,
    ):

        self.model_path = Path(model_path)
        self.device = device

        self.model = None
        self.generator = None
        self.ollama_generator = ollama_generator or OllamaGenerator()

        # Protect model loading and generation.
        self.lock = Lock()

    def list_models(self) -> ModelCatalogResponse:
        models = []
        has_config = (self.model_path / "config.json").is_file()
        weight_patterns = ("model.safetensors", "pytorch_model.bin", "model-*.safetensors", "pytorch_model-*.bin")
        has_weights = any(
            path.is_file()
            for pattern in weight_patterns
            for path in self.model_path.glob(pattern)
        ) if has_config else False
        if has_config and has_weights:
            models.append(
                {
                    "id": "evalarena-gpt2",
                    "name": "EvalArena-GPT2",
                    "provider": "local",
                }
            )
        # Keep the mounted checkpoint usable during a provider outage.
        try:
            installed = self.ollama_generator.list_models()
        except (RuntimeError, TimeoutError):
            if not models:
                raise
            installed = []
        models.extend(
            {
                "id": model["name"],
                "name": model["name"],
                "provider": "ollama",
                "parameter_size": model.get("parameter_size"),
                "size_bytes": model.get("size_bytes"),
            }
            for model in installed
        )
        return ModelCatalogResponse(models=models)

    def generate_ollama(self, request: OllamaGenerationRequest) -> OllamaGenerationResponse:
        result = self.ollama_generator.generate_completion(
            request.prompt,
            model_name=request.model_name,
            max_new_tokens=request.max_new_tokens,
            strategy=request.strategy,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            seed=request.seed,
        )
        return OllamaGenerationResponse(
            model_name=request.model_name,
            prompt=request.prompt,
            strategy=request.strategy,
            full_text=request.prompt + result["generated_text"],
            **result,
        )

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
