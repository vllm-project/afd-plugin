# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

# Importing the fixture keeps it visible here without declaring
# pytest_plugins in a non-top-level conftest.
from tests.unit.fakes.platform import afd_vendor  # noqa: F401
from tests.unit.fakes.routing_ids_op import registered_routing_ids_op  # noqa: F401
