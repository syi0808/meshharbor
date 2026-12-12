import { MagnifyingGlassIcon } from '@phosphor-icons/react';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import { Field, FieldLabel } from '@/components/ui/field';
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from '@/components/ui/input-group';
import { NativeSelect, NativeSelectOption } from '@/components/ui/native-select';
import { Disclosure } from './Disclosure';
import { EMPTY_ASSET_BROWSER_FILTERS, type AssetBrowserFilters, type AssetOriginFilter } from './inventory';

export function InventorySearch({ filters, active, query, disabled, onSearchInput, onApply }: {
  filters: AssetBrowserFilters;
  active: boolean;
  query: string;
  disabled: boolean;
  onSearchInput: (query: string) => void;
  onApply: (filters: AssetBrowserFilters) => void;
}) {
  return <>
    <form role="search" aria-label="Asset inventory" onSubmit={(event) => {
      event.preventDefault();
      onApply({ ...filters, query: query.trim() });
    }}>
      <InputGroup>
        <InputGroupInput
          id="asset-filename"
          aria-label="Search assets by filename"
          type="search"
          maxLength={256}
          value={query}
          onChange={event => onSearchInput(event.currentTarget.value)}
          placeholder="Search assets"
        />
        <InputGroupAddon align="inline-end" className="py-0">
          <InputGroupButton type="submit" aria-label="Search" title="Search" size="icon-xs"
            disabled={disabled}><MagnifyingGlassIcon aria-hidden="true" /></InputGroupButton>
        </InputGroupAddon>
      </InputGroup>
    </form>
    <Disclosure className="min-w-0 text-muted-foreground" title={active ? 'Filters · Active' : 'Filters'}>
      <div className="mt-2 grid gap-2">
        {filters.kind === 'mesh' && <Field orientation="horizontal">
          <Checkbox id="show-all-versions" checked={filters.allVersions === true} disabled={disabled}
            onCheckedChange={checked => onApply({ ...filters, allVersions: checked === true })} />
          <FieldLabel htmlFor="show-all-versions">Show all mesh versions</FieldLabel>
        </Field>}
        <Field className="min-w-0">
          <FieldLabel htmlFor="asset-origin">Origin</FieldLabel>
          <NativeSelect
            className="w-full"
            id="asset-origin"
            aria-label="Filter assets by origin"
            value={filters.origin}
            disabled={disabled}
            onChange={(event) => onApply({
              ...filters,
              query: query.trim(),
              origin: event.currentTarget.value as AssetOriginFilter,
            })}
          >
            <NativeSelectOption value="all">All assets</NativeSelectOption>
            <NativeSelectOption value="original">{filters.kind === 'mesh' && !filters.allVersions ? 'Imported models' : 'Originals'}</NativeSelectOption>
            <NativeSelectOption value="derived">{filters.kind === 'mesh' && !filters.allVersions ? 'Generated models' : 'Generated or derived assets'}</NativeSelectOption>
          </NativeSelect>
        </Field>
        {active && (
          <Button type="button" variant="ghost" size="sm" className="justify-self-start" onClick={() => onApply({ ...EMPTY_ASSET_BROWSER_FILTERS, kind: filters.kind })}>
            Clear filters
          </Button>
        )}
      </div>
    </Disclosure>
  </>;
}
