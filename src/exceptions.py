class BookwormError(Exception):
    pass


class CatalogError(BookwormError):
    pass


class BookNotFoundError(CatalogError):
    pass


class DownloadError(BookwormError):
    pass


class FileProcessingError(BookwormError):
    pass


class PreprocessingError(BookwormError):
    pass