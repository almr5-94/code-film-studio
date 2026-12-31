"""The films that come with the studio, and beside them the ones kept in CODE_FILM_HOME."""
from film.core import HOME, ROOT
if HOME != ROOT: __path__.insert(0, f"{HOME}/films")
