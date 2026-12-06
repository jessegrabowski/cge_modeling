from collections.abc import Mapping, Sequence
from functools import wraps
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytensor.xtensor.math as pxm
import xarray as xr

from pytensor.xtensor.type import XTensorVariable

from cge_modeling.base.context import modelcontext
from cge_modeling.base.utilities import dim_labels, locate_labels, subject_with_verb

if TYPE_CHECKING:
    from cge_modeling.base.cge import CGEModel

ROW = "row"
COLUMN = "col"

_UNWRAPPED = {"__init__", "__hash__", "__eq__", "__class_getitem__", "__init_subclass__", "sel"}


class SAMVariable(XTensorVariable):
    """
    The matrix of a SAM declared in a model, or an expression built from it.

    Its methods and operators return SAM variables, so :meth:`sel`, :meth:`eq` and :meth:`ne` stay available after
    them. An operation led by a plain variable, such as ``price * sam``, or a function of
    :mod:`pytensor.xtensor.math` returns a plain xtensor. ``==`` keeps Python's meaning, because pytensor compares
    graph variables with it.
    """

    def eq(self, other: Any) -> "SAMVariable":
        """Return where the values equal ``other``, as a boolean SAM variable."""
        return _as_sam_variable(pxm.eq(self, other))

    def ne(self, other: Any) -> "SAMVariable":
        """Return where the values differ from ``other``, as a boolean SAM variable."""
        return _as_sam_variable(pxm.neq(self, other))

    def sel(
        self,
        dims: Mapping[str, str] | None = None,
        model: "CGEModel | None" = None,
        **selections: Any,
    ) -> "SAMVariable":
        """
        Select by label, resolving the labels through the coords of ``model`` or of the active model.

        Select blocks before passing them to a function of :mod:`pytensor.xtensor.math`, such as ``pxm.where``,
        whose result has no ``sel`` by label.

        Parameters
        ----------
        dims : dict of str to str, optional
            The model dim to put each selected dim onto, for selections that keep several labels. The selected labels
            must be exactly the labels of that model dim, and the selection takes its order. Levels that all selected
            labels share are dropped before the comparison with a model dim whose labels are not a MultiIndex.
            Default is None, which allows only selections of one label or one group with one label in it.
        model : CGEModel, optional
            Model whose coords resolve the labels. Default is None, which uses the model of the enclosing ``with``
            block.
        **selections
            Labels to select, keyed by dim or by the name of a MultiIndex level of a dim, such as ``row_level_1``. A
            leading part of a MultiIndex label, such as ``"Factor"``, selects every label under it, and a level value
            selects every label that has it.

        Returns
        -------
        selected : SAMVariable
            The selection, without the dims of single labels and with each mapped dim renamed to its model dim.
        """
        model = modelcontext(model)
        coords = model.coords
        selections_by_dim = _selections_by_dim(selections, self.type.dims, coords)
        dims = {
            _dim_of_level(key, self.type.dims, coords): target
            for key, target in (dims or {}).items()
        }
        _check_dims_mapping(dims, selections_by_dim)
        for dim, length in zip(self.type.dims, self.type.shape, strict=True):
            if dim in selections_by_dim and length != len(coords[dim]):
                raise ValueError(
                    f"{dim!r} has {length} labels here and {len(coords[dim])} in the model's coords. Select in the "
                    "model the SAM belongs to"
                )

        indexers, renames = {}, {}
        for dim, dim_selections in selections_by_dim.items():
            positions = _selected_positions(dim, _as_index(coords[dim]), dim_selections)
            keeps_a_list = any(isinstance(selection, list) for _, selection in dim_selections)
            if dim not in dims:
                if positions.size == 1 and not keeps_a_list:
                    indexers[dim] = int(positions.iloc[0])
                    continue
                raise ValueError(
                    f"The selection on {dim!r} keeps several labels. Map it onto a model dim with "
                    f"dims={{{dim!r}: ...}}"
                )
            model_dim = dims[dim]
            model_labels = _as_index(coords[model_dim])
            if not isinstance(model_labels, pd.MultiIndex):
                positions.index = _without_shared_levels(positions.index)
            missing = model_labels.difference(positions.index).tolist()
            extra = positions.index.difference(model_labels).tolist()
            if missing or extra:
                raise ValueError(
                    f"The labels selected on {dim!r} do not match the coords of {model_dim!r}: missing {missing}, "
                    f"extra {extra}"
                )

            indexers[dim] = positions.reindex(model_labels).to_numpy()
            renames[dim] = model_dim

        return self.isel(indexers).rename(renames)


def _dim_of_key(key: str, sam_dims: Sequence[str], coords: Mapping[str, Any]) -> str:
    """Return the dim that ``key`` names, either directly or as the name of one of its MultiIndex levels."""
    dim = _dim_of_level(key, sam_dims, coords)
    if dim in coords:
        return dim
    raise ValueError(
        f"Unknown dimension {key!r}. Model dims are {list(coords)}, and the levels of the SAM's dims are "
        f"{list(_level_dims(sam_dims, coords))}."
    )


def _dim_of_level(key: str, sam_dims: Sequence[str], coords: Mapping[str, Any]) -> str:
    """Return the dim whose MultiIndex level ``key`` names, or ``key`` itself when it names no level."""
    return _level_dims(sam_dims, coords).get(key, key)


def _level_dims(sam_dims: Sequence[str], coords: Mapping[str, Any]) -> dict[str, str]:
    return {
        name: dim
        for dim in sam_dims
        if isinstance(coords.get(dim), pd.MultiIndex)
        for name in coords[dim].names
    }


def _selections_by_dim(
    selections: Mapping[str, Any], sam_dims: Sequence[str], coords: Mapping[str, Any]
) -> dict[str, list[tuple[str | None, Any]]]:
    """Group ``selections`` by the dim they select on, as pairs of a level name, or None for the dim, and labels."""
    by_dim: dict[str, list[tuple[str | None, Any]]] = {}
    for key, selection in selections.items():
        dim = _dim_of_key(key, sam_dims, coords)
        by_dim.setdefault(dim, []).append((None if key == dim else key, selection))
    return by_dim


def _selected_positions(
    dim: str, labels: pd.Index, dim_selections: list[tuple[str | None, Any]]
) -> pd.Series:
    """Return the positions the selections on ``dim`` keep, in selection order, indexed by their full labels."""
    positions = pd.Series(np.arange(len(labels)), index=labels)
    for level, selection in dim_selections:
        if level is None:
            continue
        values = selection if isinstance(selection, list) else [selection]
        level_values = labels.get_level_values(level)
        known_values = set(level_values)
        unknown = [value for value in values if value not in known_values]
        if unknown:
            subject = (
                f"{unknown[0]!r} is not a value"
                if len(unknown) == 1
                else f"{unknown} are not values"
            )
            raise KeyError(
                f"{subject} of level {level!r} of dimension {dim!r}: {list(level_values.unique())}."
            )
        positions = positions.loc[positions.index.get_level_values(level).isin(values)]

    for level, selection in dim_selections:
        if level is None:
            positions = locate_labels(dim, positions, selection)

    kept = np.atleast_1d(np.asarray(positions)).astype(int)
    if kept.size == 0:
        raise ValueError(f"The selections on {dim!r} keep no labels.")
    return pd.Series(kept, index=labels[kept])


def _without_shared_levels(labels: pd.Index) -> pd.Index:
    """Drop the MultiIndex levels whose value every label shares, keeping at least the last level."""
    if not isinstance(labels, pd.MultiIndex):
        return labels
    shared = [
        level for level in range(labels.nlevels) if labels.get_level_values(level).nunique() == 1
    ]
    if len(shared) == labels.nlevels:
        shared = shared[:-1]
    return labels.droplevel(shared) if shared else labels


def _check_dims_mapping(dims: Mapping[str, str], selections: Mapping[str, Any]) -> None:
    unselected = sorted(set(dims) - set(selections))
    if unselected:
        raise ValueError(f"dims maps {unselected}, which are not selected")
    targets = list(dims.values())
    repeated = sorted({target for target in targets if targets.count(target) > 1})
    if repeated:
        raise ValueError(
            f"dims maps several selections onto {repeated}. Give each selection its own model dim, such as a second "
            "dim with the same labels"
        )


def _as_index(labels: Sequence[Any] | pd.Index) -> pd.Index:
    return labels if isinstance(labels, pd.Index) else pd.Index(labels)


def values_in_coords(
    name: str, value: Any, dims: Sequence[str], coords: Mapping[str, Sequence[Any] | pd.Index]
) -> np.ndarray:
    """
    Return ``value`` as an array ordered by ``coords`` along ``dims``.

    A pandas or xarray ``value`` is aligned by its labels, so it may list them in any order. An xarray dim without
    labels, and any other value, is taken in the order it is given.

    Parameters
    ----------
    name : str
        Name of the datum, for error messages.
    value : array_like, pandas.Series, pandas.DataFrame or xarray.DataArray
        The new values.
    dims : sequence of str
        Dims of the datum, in order.
    coords : mapping of str to sequence or pandas.Index
        Labels of each dim, such as a model's coords.

    Returns
    -------
    values : ndarray
        ``value`` with its axes in ``dims`` order and each axis in the order of ``coords``.
    """
    if isinstance(value, xr.DataArray):
        if set(map(str, value.dims)) != set(dims):
            raise ValueError(
                f"Data {name!r} has dims {list(dims)}, but the new values have dims {list(value.dims)}."
            )
        value = value.transpose(*dims)
        axis_labels = [value.indexes.get(dim) for dim in dims]
    elif isinstance(value, pd.DataFrame | pd.Series):
        axis_labels = (
            [value.index] if isinstance(value, pd.Series) else [value.index, value.columns]
        )
        if len(axis_labels) != len(dims):
            raise ValueError(
                f"Data {name!r} has dims {list(dims)}, but the new values are a {type(value).__name__} with "
                f"{len(axis_labels)} axes. Pass an array, or labels for every dim."
            )
    else:
        return np.asarray(value)

    positions = []
    for dim, labels in zip(dims, axis_labels, strict=True):
        target = _as_index(coords[dim])
        if labels is None:
            length = value.sizes[dim]
            if length != len(target):
                raise ValueError(
                    f"The new values for data {name!r} have {length} entries along {dim!r}, but "
                    f"model.coords[{dim!r}] has {len(target)}. Pass values of that length, or label them."
                )
            positions.append(np.arange(len(target)))
            continue
        indexer = pd.Index(labels).get_indexer(target)
        if len(labels) != len(target) or (indexer < 0).any():
            raise ValueError(
                f"The new values for data {name!r} label {dim!r} differently from the model's coords for it. Pass "
                f"labels that match model.coords[{dim!r}], or an array ordered like them."
            )
        positions.append(indexer)
    return np.asarray(value)[np.ix_(*positions)]


def _as_sam_variable(value: Any) -> Any:
    if isinstance(value, XTensorVariable):
        value.__class__ = SAMVariable
    elif isinstance(value, tuple | list):
        return type(value)(_as_sam_variable(item) for item in value)
    return value


def _returning_sam_variable(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        return _as_sam_variable(function(*args, **kwargs))

    return wrapper


for _name, _attribute in vars(XTensorVariable).items():
    if _name in _UNWRAPPED:
        continue
    if isinstance(_attribute, property):
        setattr(SAMVariable, _name, property(_returning_sam_variable(_attribute.fget)))
    elif callable(_attribute):
        setattr(SAMVariable, _name, _returning_sam_variable(_attribute))


def register_sam(
    name: str,
    data: pd.DataFrame | xr.DataArray | np.ndarray | None = None,
    dims: Sequence[str] | None = None,
    model: "CGEModel | None" = None,
    extract_coords: bool = True,
) -> SAMVariable:
    """Register a SAM's matrix on ``model`` as data, as ``SymbolicSAM`` does inside a model, and return it."""
    if not isinstance(name, str):
        raise TypeError(
            f"Inside a model, SymbolicSAM(name, data=...) declares a SAM, and its name must be a str, not "
            f"{type(name).__name__}. Build an estimation SymbolicSAM outside the model block"
        )
    model = modelcontext(model)
    model._check_object_name(name)
    new_coords: dict[str, list[Any] | pd.MultiIndex] = {}
    if data is not None and dims is None:
        if not extract_coords:
            raise ValueError(
                "Pass dims, or extract_coords=True to take them from the data's labels"
            )
        dims, data_coords = _labeled_dims_and_coords(data)
        new_coords = _new_coords(model, name, data_coords)
    if dims is None:
        raise ValueError("Pass dims, or data to take them from")

    values = None
    if data is not None:
        values = (
            data.transpose(*dims).to_numpy() if isinstance(data, xr.DataArray) else np.asarray(data)
        )
        values = values.astype(float)

    model.coords.update(new_coords)
    matrix = model._register_data(
        name=name,
        value=values,
        dims=tuple(dims),
        description=None,
        latex_name=None,
        extend_subscript=False,
    )
    matrix.__class__ = SAMVariable
    return matrix


def _labeled_dims_and_coords(
    data: pd.DataFrame | xr.DataArray | np.ndarray,
) -> tuple[tuple[str, ...], dict[str, pd.Index]]:
    if isinstance(data, xr.DataArray):
        return tuple(map(str, data.dims)), {
            str(dim): data.indexes[dim] for dim in data.dims if dim in data.indexes
        }
    if isinstance(data, pd.DataFrame):
        dims = (
            ROW if data.index.name is None else str(data.index.name),
            COLUMN if data.columns.name is None else str(data.columns.name),
        )
        if dims[0] == dims[1]:
            raise ValueError(
                f"The data's index and columns are both named {dims[0]!r}, which would give the SAM one dim twice. "
                "Rename one axis, or pass dims"
            )
        return dims, dict(zip(dims, (data.index, data.columns), strict=True))
    raise TypeError(
        f"Taking dims and coords from data needs a pandas DataFrame or an xarray DataArray, not "
        f"{type(data).__name__}. Pass dims"
    )


def _new_coords(
    model: "CGEModel", name: str, coords: Mapping[str, pd.Index]
) -> dict[str, list[Any] | pd.MultiIndex]:
    """
    Return the coords of ``coords`` that ``model`` lacks, after checking that the dims it has agree and that the new
    dims and their levels share no name with the SAM or the model's objects.
    """
    labels_by_dim = {dim: dim_labels(dim, labels) for dim, labels in coords.items()}
    conflicting = [
        dim
        for dim, labels in labels_by_dim.items()
        if dim in model.coords and not _as_index(model.coords[dim]).equals(_as_index(labels))
    ]
    if conflicting:
        raise ValueError(
            f"The data's labels for {conflicting} differ from the model's coords for them"
        )

    new_coords = {dim: labels for dim, labels in labels_by_dim.items() if dim not in model.coords}
    new_names = [
        *new_coords,
        *(
            level
            for labels in new_coords.values()
            if isinstance(labels, pd.MultiIndex)
            for level in labels.names
        ),
    ]
    object_names = {
        name,
        *model.variable_names,
        *model.parameter_names,
        *model.data_names,
        *model.deterministic_names,
    }
    clashes = [new_name for new_name in new_names if new_name in object_names]
    if clashes:
        raise ValueError(
            "The data would add dims or levels with names of the SAM or of model objects: "
            f"{subject_with_verb(clashes, singular='is', plural='are')} taken. Rename the data's axes, or "
            "pass dims"
        )
    return new_coords
