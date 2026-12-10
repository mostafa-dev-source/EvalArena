# Manages registered datasets and their versions.

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from evalarena.database.models import Dataset, DatasetVersion

from evalarena.database.repositories.base_repository import (
    BaseRepository,
)


class DatasetRepository(BaseRepository[Dataset]):

    def __init__(self, session: Session):

        super().__init__(session, Dataset)

    def get_by_name(self, name: str) -> Dataset | None:

        # Find a registered dataset.
        statement = select(Dataset).where(
            Dataset.name == name
        )

        return self.session.scalars(
            statement
        ).one_or_none()


class DatasetVersionRepository(BaseRepository[DatasetVersion]):

    def __init__(self, session: Session):

        super().__init__(session, DatasetVersion)

    def get_version(
        self,
        dataset_id: UUID,
        version: str,
    ) -> DatasetVersion | None:

        # Find an exact dataset version.
        statement = select(DatasetVersion).where(
            DatasetVersion.dataset_id == dataset_id,
            DatasetVersion.version == version,
        )

        return self.session.scalars(
            statement
        ).one_or_none()

    def get_versions(
        self,
        dataset_id: UUID,
        offset: int = 0,
        limit: int = 100,
    ) -> list[DatasetVersion]:

        if offset < 0 or not 1 <= limit <= 1000:
            raise ValueError("Invalid pagination")

        statement = (
            select(DatasetVersion)
            .where(
                DatasetVersion.dataset_id == dataset_id
            )
            .order_by(
                DatasetVersion.created_at.desc(),
                DatasetVersion.id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(
            self.session.scalars(statement).all()
        )