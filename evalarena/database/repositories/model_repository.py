# Manages registered AI models and their versions.

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from evalarena.database.models import Model, ModelVersion

from evalarena.database.repositories.base_repository import (
    BaseRepository,
)


class ModelRepository(BaseRepository[Model]):

    def __init__(self, session: Session):

        super().__init__(session, Model)

    def get_by_name(self, name: str) -> Model | None:

        # Find a registered model by its unique name.
        statement = select(Model).where(
            Model.name == name
        )

        return self.session.scalars(
            statement
        ).one_or_none()


class ModelVersionRepository(BaseRepository[ModelVersion]):

    def __init__(self, session: Session):

        super().__init__(session, ModelVersion)

    def get_version(
        self,
        model_id: UUID,
        version: str,
    ) -> ModelVersion | None:

        # Find a specific version of a model.
        statement = select(ModelVersion).where(
            ModelVersion.model_id == model_id,
            ModelVersion.version == version,
        )

        return self.session.scalars(
            statement
        ).one_or_none()

    def get_versions(
        self,
        model_id: UUID,
        offset: int = 0,
        limit: int = 100,
    ) -> list[ModelVersion]:

        if offset < 0 or not 1 <= limit <= 1000:
            raise ValueError("Invalid pagination")

        # Retrieve versions from newest to oldest.
        statement = (
            select(ModelVersion)
            .where(ModelVersion.model_id == model_id)
            .order_by(
                ModelVersion.created_at.desc(),
                ModelVersion.id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(
            self.session.scalars(statement).all()
        )