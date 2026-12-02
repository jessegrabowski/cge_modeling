from collections.abc import Mapping, Sequence
from functools import wraps
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytensor.xtensor.math as pxm
import xarray as xr

from pytensor.xtensor.type import XTensorVariable

from cge_modeling.base.context import modelcontext
from cge_modeling.base.utilities import dim_labels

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

        Parameters
        ----------
        dims : dict of str to str, optional
            The model dim to put each selected dim onto, for selections that keep several labels. The selected labels
            must be exactly the labels of that model dim, and the selection takes its order. Default is None, which
            allows only selections of one label or one group with one label in it.
        model : CGEModel, optional
            Model whose coords resolve the labels. Default is None, which uses the model of the enclosing ``with``
            block.
        **selections
            Labels to select, keyed by dim. A leading part of a MultiIndex label, such as ``"Factor"``, selects every
            label under it.

        Returns
        -------
        selected : SAMVariable
            The selection, without the dims of single labels and with each mapped dim renamed to its model dim.
        """
        model = modelcontext(model)
        coords = model.coords
        dims = {} if dims is None else dims
        _check_dims_mapping(dims, selections)
        for dim, length in zip(self.type.dims, self.type.shape, strict=True):
            if dim in selections and length != len(coords[dim]):
                raise ValueError(
                    f"{dim!r} has {length} labels here and {len(coords[dim])} in the model's coords. Select in the "
                    "model the SAM belongs to"
                )

        indexers, renames = {}, {}
        for dim, selection in selections.items():
            positions = model.label_positions(dim, selection)
            if isinstance(positions, int):
                indexers[dim] = positions
                continue

            if dim not in dims:
                raise ValueError(
                    f"The selection on {dim!r} keeps several labels. Map it onto a model dim with "
                    f"dims={{{dim!r}: ...}}"
                )
            model_dim = dims[dim]
            selected_labels = pd.Series(
                np.asarray(positions), index=_remaining_labels(coords[dim], selection)
            )
            model_labels = _as_index(coords[model_dim])
            missing = model_labels.difference(selected_labels.index).tolist()
            extra = selected_labels.index.difference(model_labels).tolist()
            if missing or extra:
                raise ValueError(
                    f"The labels selected on {dim!r} do not match the coords of {model_dim!r}: missing {missing}, "
                    f"extra {extra}"
                )

            indexers[dim] = selected_labels.reindex(model_labels).to_numpy()
            renames[dim] = model_dim

        return self.isel(indexers).rename(renames)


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


def _remaining_labels(labels: Sequence[Any] | pd.Index, selection: Any) -> pd.Index:
    """Return the labels a selection keeps, without the MultiIndex levels it fixed."""
    return pd.Series(np.arange(len(labels)), index=_as_index(labels)).loc[selection].index


def _as_index(labels: Sequence[Any] | pd.Index) -> pd.Index:
    return labels if isinstance(labels, pd.Index) else pd.Index(labels)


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
    if data is not None and dims is None:
        if not extract_coords:
            raise ValueError(
                "Pass dims, or extract_coords=True to take them from the data's labels"
            )
        dims, data_coords = _labeled_dims_and_coords(data)
        _add_coords(model, data_coords)
    if dims is None:
        raise ValueError("Pass dims, or data to take them from")

    values = None
    if data is not None:
        values = (
            data.transpose(*dims).to_numpy() if isinstance(data, xr.DataArray) else np.asarray(data)
        )
        values = values.astype(float)

    matrix = model._register_data(
        name=name,
        value=values,
        dims=tuple(dims),
        description=None,
        latex_name=None,
        extend_subscript=False,
        frozen=False,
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


def _add_coords(model: "CGEModel", coords: Mapping[str, pd.Index]) -> None:
    """Add ``coords`` to the model's coords, after checking that every dim the model already has agrees."""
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
    model.coords.update(
        {dim: labels for dim, labels in labels_by_dim.items() if dim not in model.coords}
    )
